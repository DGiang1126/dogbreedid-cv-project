"""Development-only companion loader checks; all image bytes are synthetic."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import pytest
from PIL import Image

from src.vlm import contracts as c, evidence as e
from src.vlm.assistant_knowledge import LookupKind
from src.vlm.pilot_assistant import INPUT_NAMES, load_local_pilot_corpus


def line_bytes(rows):
    return b"\n".join(c.encode_record(row) for row in rows) + b"\n"


def build(tmp_path, *, image_rewrite=None, questions_rewrite=None, plan_rewrite=None):
    images = tmp_path / "images"
    images.mkdir()
    buff = BytesIO()
    Image.new("RGB", (16, 16), "red").save(buff, "PNG")
    raw = buff.getvalue()
    (images / "mock.png").write_bytes(raw)
    image = e.PilotImage(image_id="mock", sample_id="img-mock", image_ref="images/mock.png", image_digest=sha256(raw).hexdigest(),
        source_ref="synthetic-only", usage_permission="test fixture", audit_status=e.AuditStatus.PENDING,
        perceptual_hash="01" * 32)
    q = e.Question(image_id="mock", question_id="Q01", sample_id="img-mock-q1", question="Ảnh có màu gì?",
                   category=e.QuestionCategory.GENERAL_VISUAL_OBSERVATION)
    plan = {"revision": "test-fixture", "cnn_context": None, "items": [{"image_id": q.image_id,
        "question_id": q.question_id, "sample_id": q.sample_id, "lookup_kind": "not_needed", "named_mentions": [],
        "explicit_class_ids": [], "policy_mode": "observation_only"}]}
    records = [image] if image_rewrite is None else image_rewrite(image)
    questions = [q] if questions_rewrite is None else questions_rewrite(q)
    if plan_rewrite is not None:
        plan_rewrite(plan)
    artifacts = dict(zip(INPUT_NAMES, [line_bytes(records), line_bytes(questions), json.dumps(plan).encode("utf-8")], strict=True))
    pins = {}
    for name, value in artifacts.items():
        (tmp_path / name).write_bytes(value)
        pins[name] = sha256(value).hexdigest()
    return pins, artifacts


def load(tmp_path, pins, *, confirm=True, image_count=1, questions_per_image=1):
    return load_local_pilot_corpus(tmp_path, pins=pins, revision="test-fixture", image_count=image_count,
        questions_per_image=questions_per_image, scope_ref="local-test-not-formal", confirmed_local_dev_scope=confirm)


def test_requires_confirmation_before_any_path_access(tmp_path):
    with pytest.raises(c.ContractError) as caught:
        load(tmp_path / "does-not-exist", {}, confirm=False)
    assert caught.value.code is c.ErrorCode.POLICY_BLOCKED


def test_exact_pending_manifest_and_companion_join(tmp_path):
    pins, artifacts = build(tmp_path)
    scorer = tmp_path / "scorer_draft"
    scorer.mkdir()
    (scorer / "annotations.ndjson").write_bytes(b"not a valid scorer file; runtime must never open it")
    cohort = load(tmp_path, pins)
    assert cohort.manifest.scope.phase is e.RunPhase.PILOT
    assert cohort.manifest.images["mock"].audit_status is e.AuditStatus.APPROVED
    assert cohort.manifest.questions[("mock", "Q01")].question == "Ảnh có màu gì?"
    assert not cohort.manifest.annotations
    assert cohort.intents[("mock", "Q01")].intent.kind is LookupKind.NOT_NEEDED
    assert cohort.original_manifest_sha256 == pins[INPUT_NAMES[0]]
    assert cohort.manifest.manifest_sha256 != pins[INPUT_NAMES[0]]
    assert (tmp_path / INPUT_NAMES[0]).read_bytes() == artifacts[INPUT_NAMES[0]]
    rgb = cohort.load_rgb("mock", max_pixels=1000)
    runtime = e.project_runtime_input(cohort.manifest, image_id="mock", image=rgb,
                                    operation=c.Operation.VQA, question_id="Q01")
    assert runtime.image.image_digest == cohort.manifest.images["mock"].image_digest
    assert runtime.question == "Ảnh có màu gì?"
    with pytest.raises(c.ContractError):
        e.project_runtime_input(cohort.manifest, image_id="mock", image=rgb, operation=c.Operation.VQA, question_id="Q02")


def test_input_byte_pins_detect_change(tmp_path):
    pins, _ = build(tmp_path)
    with (tmp_path / INPUT_NAMES[1]).open("ab") as f:
        f.write(b" ")
    with pytest.raises(c.ContractError) as caught:
        load(tmp_path, pins)
    assert caught.value.code is c.ErrorCode.HASH_MISMATCH


def test_actual_image_bytes_rechecked_before_decode(tmp_path):
    pins, _ = build(tmp_path)
    cohort = load(tmp_path, pins)
    with (tmp_path / "images/mock.png").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(c.ContractError) as caught:
        cohort.load_rgb("mock", max_pixels=1000)
    assert caught.value.code is c.ErrorCode.HASH_MISMATCH


@pytest.mark.parametrize("ref", ["../other.png", "scorer_draft/mock.png", "images/../mock.png", "C:/other.png", "images\\mock.png"])
def test_only_image_store_refs_permitted(tmp_path, ref):
    pins, _ = build(tmp_path, image_rewrite=lambda row: [replace(row, image_ref=ref)])
    with pytest.raises(c.ContractError) as caught:
        load(tmp_path, pins)
    assert caught.value.code is c.ErrorCode.POLICY_BLOCKED


@pytest.mark.parametrize("state", [e.AuditStatus.REJECTED, e.AuditStatus.APPROVED])
def test_cannot_reinterpret_other_candidate_status(tmp_path, state):
    pins, _ = build(tmp_path, image_rewrite=lambda row: [replace(row, audit_status=state)])
    with pytest.raises(c.ContractError):
        load(tmp_path, pins)


def test_duplicate_slots_rejected(tmp_path):
    pins, _ = build(tmp_path, questions_rewrite=lambda row: [row, replace(row, sample_id="different")])
    with pytest.raises(c.ContractError):
        load(tmp_path, pins, questions_per_image=2)


def test_reject_wrong_image_slot(tmp_path):
    pins, _ = build(tmp_path, questions_rewrite=lambda row: [replace(row, image_id="different")])
    with pytest.raises(c.ContractError):
        load(tmp_path, pins)


@pytest.mark.parametrize("field,value", [("explicit_class_ids", [7]), ("expected_answer", "hidden"),
                                           ("class_id", 7), ("lookup_kind", "image_only"),
                                           ("sample_id", "mismatch"), ("policy_mode", "breed_context_allowed")])
def test_runtime_plan_rejects_hidden_fields_and_unapproved_lookup(tmp_path, field, value):
    pins, _ = build(tmp_path, plan_rewrite=lambda plan: plan["items"][0].update({field: value}))
    with pytest.raises(c.ContractError):
        load(tmp_path, pins)


def test_pilot_rejects_formal_image_record(tmp_path):
    def convert(row):
        return [e.VlmEvalImage(image_id=row.image_id, sample_id=row.sample_id, image_ref=row.image_ref,
            source_url="https://example.test/fixture", usage_permission=row.usage_permission, collection_date="2026-11-30",
            class_id=None, group=e.ImageGroup.NON_DOG, image_digest=row.image_digest,
            perceptual_hash=row.perceptual_hash, audit_status=e.AuditStatus.PENDING,
            question_ids=("Q01",), annotation_provenance="synthetic")]
    pins, _ = build(tmp_path, image_rewrite=convert)
    with pytest.raises(c.ContractError):
        load(tmp_path, pins)


def test_pilot_prompt_examples_do_not_prefill_observed_color_and_disposition_is_distinct():
    from src.vlm.assistant import _output_example, _operation_instruction, PROMPT_VERSION
    assert "v8" in PROMPT_VERSION
    for operation in c.Operation:
        example = _output_example(operation)
        content = c.decode_record(json.dumps(example, ensure_ascii=False).encode("utf-8"), c.GeneratedContent)
        prompt = _operation_instruction(operation, None)
        if operation is c.Operation.ATTRIBUTES:
            assert content.disposition is c.Disposition.NOT_APPLICABLE
            assert '"disposition":"not_applicable"' in prompt and "không phải trạng thái nhìn thấy" in prompt
        if operation is not c.Operation.VQA:
            color = next(item for item in content.attributes if item.attribute_id == "coat_color")
            assert color.value is None and color.visibility is c.Visibility.UNKNOWN
            assert "mảng JSON" in prompt and "không gán màu từ câu hỏi" in prompt
            assert '"attributes":[{' not in prompt  # no prefilled JSON output values
        else:
            assert content.attributes == ()


def test_restricted_comparison_scope_binds_question_bytes_and_rejects_unknown_id(tmp_path):
    from src.vlm.pilot_assistant import execution_questions_bytes, restrict_local_pilot_corpus
    pins, _ = build(tmp_path)
    corpus = load(tmp_path, pins)
    subset = restrict_local_pilot_corpus(corpus, ("mock",), scope_ref="comparison-fixture")
    assert subset.manifest.scope.scope_ref == "comparison-fixture"
    assert subset.manifest.images.keys() == corpus.manifest.images.keys()
    assert execution_questions_bytes(subset) == (tmp_path / INPUT_NAMES[1]).read_bytes()
    assert subset.original_manifest_sha256 == corpus.original_manifest_sha256
    with pytest.raises(c.ContractError):
        restrict_local_pilot_corpus(corpus, ("missing",), scope_ref="bad")
