"""Exercise the E14 admission and evidence path without VLM-Eval or weights."""
from dataclasses import replace

import pytest
import yaml

from scripts.evaluate_vlm_assistant import json_bytes
from scripts.evaluate_vlm_assistant_formal import CONFIGS, FormalRunInput, check_draft_configs, run_formal_pair
from scripts.review_vlm_assistant import (
    AgreementWeights, ReviewGrade, _agreement, load_completed_review_source, prepare_review_batch, score_review,
    write_review_batch,
)
from src.vlm import contracts as c, evidence as e
from src.vlm.assistant import BackendFailure, GenerationReply, InputEvidence, PreparedCall
from src.vlm.assistant_knowledge import PUBLISHED_KB_V1_MANIFEST_SHA256, load_assistant_knowledge
from src.vlm.qwen_backend import QWEN_MODEL, QWEN_REVISION

from . import evidence_fixtures as ef, fixtures as f
from .test_assistant import valid_raw


QUESTIONS = {
    "answered": "Giống Siberian Husky thường có đặc điểm gì?",
    "abstained": "Tai trong ảnh có thấy rõ không?",
    "bad-json": "Samoyed thường có đặc điểm gì?",
    "timed-out": "Mô tả phần thân trong ảnh.",
    "blocked": "Câu hỏi bị chặn trong phạm vi kiểm thử.",
}
NAMED_MENTIONS = {"answered": ["Siberian Husky"], "bad-json": ["Samoyed"]}


def processed_digest(image_digest, question):
    return f.digest(json_bytes([image_digest, question]))


class SyntheticBackend:
    tokenizer_revision = QWEN_REVISION

    def __init__(self, *, change_kb_inputs=False, change_on_reprepare=False):
        self.change_kb_inputs = change_kb_inputs
        self.change_on_reprepare = change_on_reprepare
        self.prepared = set()
        self.generated = []

    def count_context_tokens(self, context):
        return len(context.split()) if context else 0

    def prepare(self, request, prompt, *, profile, limits):
        slot = request.eval_ref, request.image_digest, request.question
        changed = (self.change_kb_inputs and request.eval_ref.experiment_id == "E14-B"
                   or self.change_on_reprepare and slot in self.prepared)
        self.prepared.add(slot)
        native_hash = f.digest(b"changed fixture input") if changed else processed_digest(*slot[1:])
        kb_tokens = self.count_context_tokens(request.kb_context)
        return PreparedCall(request, InputEvidence(64 + kb_tokens, kb_tokens, native_hash))

    def generate(self, prepared, *, profile, limits):
        request = prepared.payload
        self.generated.append(request)
        assert request.cnn_context is None and request.intermediate_attributes is None
        if request.question == QUESTIONS["timed-out"]:
            raise BackendFailure(c.ErrorCode.TIMEOUT, dispatched=True, generation_ms=1.0)
        raw = "{" if request.question == QUESTIONS["bad-json"] else valid_raw(
            request.operation, sources=request.allowed_source_ids[:1],
            abstained=request.question == QUESTIONS["abstained"],
        )
        return GenerationReply(raw, 1.0, 32)


@pytest.fixture(scope="module")
def kb_release():
    return load_assistant_knowledge(CONFIGS[0].parents[2], expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)


@pytest.fixture
def formal_case(kb_release, tmp_path):
    images = tuple(ef.image_row(image_id) for image_id in QUESTIONS)
    questions = tuple(replace(ef.question_row(image_id), question=question) for image_id, question in QUESTIONS.items())
    manifest_raw = ef.ndjson(*images)
    question_raw = ef.ndjson(*questions)
    annotation_raw = ef.ndjson(*(
        replace(ef.annotation_row(image_id), answerability=e.Answerability.ABSTENTION_EXPECTED, expected_answer=None)
        if image_id == "abstained" else ef.annotation_row(image_id) for image_id in QUESTIONS
    ))
    manifest = e.validate_manifest(
        manifest_raw, expected_sha256=f.digest(manifest_raw), scope=ef.scope_for(*images),
        questions_raw=question_raw, questions_sha256=f.digest(question_raw),
        annotations_raw=annotation_raw, annotations_sha256=f.digest(annotation_raw),
    )
    policy_raw = json_bytes([
        {"image_id": key, "question_id": ef.QUESTION_ID,
         "policy_mode": "breed_context_allowed" if key in NAMED_MENTIONS else None if key == "blocked" else "observation_only",
         "lookup_kind": "named_breeds" if key in NAMED_MENTIONS else "not_needed",
         "named_mentions": NAMED_MENTIONS.get(key, [])}
        for key in QUESTIONS
    ])
    artifacts = {"fixture/images.ndjson": manifest_raw, "fixture/questions.ndjson": question_raw,
                 "fixture/annotations.ndjson": annotation_raw, "fixture/policy.json": policy_raw}
    fixtures = f.make_artifacts()
    inputs = []
    for variant, path in zip(("A", "B"), CONFIGS, strict=True):
        run, trusted = ef.make_run(f"E14-{variant}", fixtures, manifest=manifest, status=e.RunExecutionStatus.RUNNING)
        config = yaml.safe_load(path.read_bytes())
        config["status"] = "locked"
        config["shared"].update(
            lock_ref=run.lock_ref, profile_approval_ref="synthetic-profile-only",
            manifest_sha256=manifest.manifest_sha256, questions_sha256=manifest.questions_sha256,
            annotations_sha256=manifest.annotations_sha256, rubric_version=run.rubric_version,
            mapping_sha256=kb_release.mapping.mapping_sha256, policy_plan_sha256=f.digest(policy_raw),
        )
        config_raw = yaml.safe_dump(config).encode("utf-8")
        run = replace(
            run, config_sha256=f.digest(config_raw), mapping_sha256=kb_release.mapping.mapping_sha256,
            profiles=(e.RunProfileRef(profile_id=config["shared"]["profile_id"], model=QWEN_MODEL),),
            artifact_hashes={key: f.digest(raw) for key, raw in artifacts.items()},
            kb_sha256=kb_release.knowledge.kb_sha256 if variant == "B" else c.MISSING,
        )
        trusted = replace(trusted, provenance=run, knowledge=kb_release.knowledge if variant == "B" else None)
        inputs.append(FormalRunInput(trusted, config_raw, artifacts))
    a, b = inputs
    pair = e.E14PairLock(
        a=a.trusted.provenance.eval_ref, b=b.trusted.provenance.eval_ref,
        paired_group_id=a.trusted.provenance.paired_group_id, answer_stage=c.Operation.ATTRIBUTES_AND_VQA,
        shared_extraction=False, shared_inputs={
            (row.image_id, row.question_id): processed_digest(manifest.images[row.image_id].image_digest, row.question)
            for row in questions
        },
    )
    opened = []
    by_ref = {row.image_ref: row for row in images}

    def load_rgb(image_ref, image_digest, max_pixels):
        row = by_ref[image_ref]
        assert row.image_id != "blocked" and row.image_digest == image_digest and max_pixels > 0
        opened.append(image_ref)
        return ef.make_image(row.image_id)

    return a, b, {
        "pair": pair, "question_policy": policy_raw, "release": kb_release,
        "load_rgb": load_rgb, "output_root": tmp_path / "synthetic",
    }, opened


def records(root, ref, filename):
    return [
        e.decode_evidence_record(line) for line in
        (root / ref.experiment_id / ref.run_id / filename).read_bytes().splitlines()
    ]


def test_e14_draft_configs_agree():
    check_draft_configs()


def test_formal_pair_synthetic_keeps_full_cohort_and_actual_invocations(formal_case):
    a, b, options, opened = formal_case
    backend = SyntheticBackend()
    runs = run_formal_pair(a, b, backend=backend, **options)
    assert len(opened) == 4
    assert len(backend.generated) == 8
    for run in runs:
        assert run.execution_status is e.RunExecutionStatus.COMPLETED
        ref = run.eval_ref
        traces = {trace.image_id: trace for trace in records(options["output_root"], ref, "vqa_traces.ndjson")}
        assert traces.keys() == QUESTIONS.keys()
        assert len(records(options["output_root"], ref, "invocations.ndjson")) == 4
        assert traces["answered"].validated_model_output.generated.disposition is c.Disposition.ANSWERED
        assert traces["abstained"].validated_model_output.generated.disposition is c.Disposition.ABSTAINED
        assert traces["bad-json"].reason_code is c.ErrorCode.INVALID_OUTPUT
        assert traces["bad-json"].raw_model_output == "{"
        assert traces["timed-out"].reason_code is c.ErrorCode.TIMEOUT
        assert traces["blocked"].policy_blocked and not traces["blocked"].invocation_refs
        assert all(trace.controller_generated_response is None for trace in traces.values())
        assert traces["answered"].retrieval_status is (
            c.RetrievalStatus.HIT if ref.experiment_id == "E14-B" else c.RetrievalStatus.NOT_APPLICABLE
        )
        assert traces["bad-json"].retrieval_status is (
            c.RetrievalStatus.MISS if ref.experiment_id == "E14-B" else c.RetrievalStatus.NOT_APPLICABLE
        )
    assert all(not request.kb_context for request in backend.generated if request.eval_ref.experiment_id == "E14-A")
    assert all(b"Synthetic scorer-only answer" not in path.read_bytes()
               for path in options["output_root"].rglob("*") if path.is_file())


@pytest.mark.parametrize("invalid", ["approval", "missing_h3", "config", "policy"])
def test_formal_admission_blocks_before_io(formal_case, invalid):
    a, b, options, opened = formal_case
    if invalid == "approval":
        a = replace(a, trusted=replace(a.trusted, approved_lock_ref=None))
    elif invalid == "missing_h3":
        incomplete = replace(a.trusted.manifest, annotations={}, annotations_sha256=None)
        a = replace(a, trusted=replace(a.trusted, manifest=incomplete))
    elif invalid == "config":
        a = replace(a, config=a.config + b"\n")
    else:
        options["question_policy"] += b"\n"
    backend = SyntheticBackend()
    with pytest.raises(c.ContractError):
        run_formal_pair(a, b, backend=backend, **options)
    assert not opened and not backend.prepared and not options["output_root"].exists()


@pytest.mark.parametrize("change_on_reprepare", [False, True])
def test_formal_native_input_drift_never_dispatches(formal_case, change_on_reprepare):
    a, b, options, _ = formal_case
    backend = SyntheticBackend(change_kb_inputs=not change_on_reprepare, change_on_reprepare=change_on_reprepare)
    with pytest.raises(c.ContractError) as got:
        run_formal_pair(a, b, backend=backend, **options)
    assert got.value.code is c.ErrorCode.TOKEN_TRUNCATION
    assert not backend.generated
    for ref in (options["pair"].a, options["pair"].b):
        assert not records(options["output_root"], ref, "invocations.ndjson")
        events = records(options["output_root"], ref, "run_events.ndjson")
        assert [event.execution_status for event in events] == [
            e.RunExecutionStatus.RUNNING, e.RunExecutionStatus.FAILED,
        ]


@pytest.fixture
def review_case(formal_case):
    a, b, options, _ = formal_case
    run_formal_pair(a, b, backend=SyntheticBackend(), **options)
    trusted = {item.trusted.provenance.eval_ref: item.trusted for item in (a, b)}
    source = load_completed_review_source(options["output_root"], pair=options["pair"], trusted_runs=trusted)
    rubric = ef.review_rubric()
    refs = {image_id: f"approved-review/{index:02}" for index, image_id in enumerate(source.manifest.images)}
    batch = prepare_review_batch(source, rubric=rubric, review_image_refs=refs, shuffle_seed=42)
    labels = []
    for trace in source.traces:
        if trace.validated_model_output is None:
            continue
        for reviewer_index, reviewer in enumerate(rubric.reviewer_ids):
            correct = trace.eval_ref.experiment_id == "E14-B" or trace.image_id == "abstained" and reviewer_index == 0
            labels.append(e.ReviewerLabel(
                reviewer_label_id=f"synthetic-review-{len(labels)}", response_id=trace.response_id,
                reviewer_id=reviewer, rubric_version=rubric.rubric_version,
                labels={"correct": correct}, submitted_at=ef.FINISH,
            ))

    def judge(review_labels, annotation, content):
        # Fixture projection. The real mapping comes from the approved rubric.
        correct = review_labels["correct"]
        return ReviewGrade(
            vqa_correct=correct, correct_attributes=tuple(
                target.attribute_id for target in annotation.target_attributes if target in content.attributes
            ),
            hallucination=not correct, claims=(int(correct), 1), correct_citations=len(content.source_ids),
            vietnamese_level="clear",
        )

    scoring = {"rubric": rubric, "review_image_refs": refs, "judge": judge,
               "retrieval_required_slots": frozenset((image_id, ef.QUESTION_ID) for image_id in NAMED_MENTIONS)}
    return source, batch, labels, scoring


def test_e14_blinded_packets_only_publish_validated_content(review_case, tmp_path):
    source, batch, labels, scoring = review_case
    assert len(batch.private_index) == len(source.traces) == 10
    assert len(batch.blinded) == 4 and all(packet.content_for_review is not None for packet in batch.blinded)
    assert batch == prepare_review_batch(
        source, rubric=scoring["rubric"], review_image_refs=scoring["review_image_refs"], shuffle_seed=42,
    )
    reviewer_file = tmp_path / "reviewer" / "blinded.ndjson"
    index_file = tmp_path / "private" / "response_index.ndjson"
    write_review_batch(batch, blinded_file=reviewer_file, private_index_file=index_file)
    write_review_batch(batch, blinded_file=reviewer_file, private_index_file=index_file)
    rows = [c.decode_json(line) for line in reviewer_file.read_bytes().splitlines()]
    assert all(set(row) == {"schema_version", "record_type", "response_id", "review_image_ref",
                            "question", "content_for_review", "rubric_version"} for row in rows)
    assert b"synthetic scorer-only" not in reviewer_file.read_bytes().lower()
    assert b"run_id" not in reviewer_file.read_bytes() and b"run_id" in index_file.read_bytes()
    with pytest.raises(c.ContractError, match="different data"):
        write_review_batch(replace(batch, blinded=batch.blinded[:-1]), blinded_file=reviewer_file,
                           private_index_file=index_file)


def test_e14_scores_wait_for_disagreement_resolution_then_keep_full_denominators(review_case):
    source, batch, labels, scoring = review_case
    conflict = next(t for t in source.traces if t.eval_ref.experiment_id == "E14-A" and t.image_id == "abstained")
    pending = score_review(source, batch, labels, (), **scoring)
    assert pending["status"] == "AWAITING_ADJUDICATION" and "branches" not in pending
    assert pending["pending_response_ids"] == [conflict.response_id]
    agreement = pending["agreement_before_adjudication"]["correct"]
    assert agreement["percent_agreement"]["percent"] == 75
    assert agreement["cohen_kappa"] == pytest.approx(0.5)
    decision = e.AdjudicatedLabel(
        response_id=conflict.response_id, rubric_version=ef.RUBRIC_VERSION,
        reviewer_label_refs=tuple(label.reviewer_label_id for label in labels if label.response_id == conflict.response_id),
        final_labels={"correct": True}, resolved_by=scoring["rubric"].adjudicator_id,
        resolution_note="Agreed fixture resolution.",
    )
    scored = score_review(source, batch, labels, (decision,), **scoring)
    assert scored["status"] == "SCORED"
    assert scored["agreement_before_adjudication"] == pending["agreement_before_adjudication"]
    assert scored["paired_vqa"] == {
        "question_pairs": 5, "a_only_correct": 0, "b_only_correct": 1, "both_correct": 1, "neither_correct": 3,
        "difference_percentage_points_b_minus_a": 20.0,
    }
    a, b = (scored["branches"][f"E14-{variant}"]["cohort"] for variant in ("A", "B"))
    assert a["vqa_accuracy"]["percent"] == 20 and b["vqa_accuracy"]["percent"] == 40
    for cohort in (a, b):
        assert cohort["planned_questions"] == 5 and cohort["policy_blocked"] == 1
        assert cohort["invalid_output_count"] == 1 and cohort["inference_failure_rate"]["numerator"] == 1
        assert cohort["json_parse_rate"]["percent"] == cohort["schema_valid_rate"]["percent"] == 40
        assert cohort["attribute_accuracy"]["percent"] == 40 and cohort["correct_abstention_rate"]["percent"] == 100
        assert cohort["validated_answer_latency_ms"]["n"] == 2
    assert a["hallucination_rate"]["percent"] == 50 and a["hallucination_full_cohort"]["percent"] == 20
    assert a["citation_correctness"]["percent"] is None and b["citation_correctness"]["percent"] == 100
    assert b["kb_citation_coverage"]["percent"] == 20
    assert b["retrieval_rates_on_required_slots"]["hit"]["percent"] == 50
    assert b["retrieval_rates_on_required_slots"]["miss"]["percent"] == 50


def test_e14_score_requires_independent_labels_for_each_reviewable_response(review_case):
    source, batch, labels, scoring = review_case
    with pytest.raises(c.ContractError, match="two independent reviewers"):
        score_review(source, batch, labels[:-1], (), **scoring)


@pytest.mark.parametrize("corruption", ["trace", "run_status"])
def test_review_reads_only_verified_completed_journals(formal_case, corruption):
    a, b, options, _ = formal_case
    runs = run_formal_pair(a, b, backend=SyntheticBackend(), **options)
    run = runs[0]
    ref = run.eval_ref
    folder = options["output_root"] / ref.experiment_id / ref.run_id
    if corruption == "trace":
        path = folder / "vqa_traces.ndjson"
        path.write_bytes(path.read_bytes() + b"\n")
        error = "SHA-256 mismatch"
    else:
        (folder / "run_provenance.json").write_bytes(c.encode_record(replace(run, execution_status=e.RunExecutionStatus.FAILED)))
        error = "completed runs"
    trusted = {item.trusted.provenance.eval_ref: item.trusted for item in (a, b)}
    with pytest.raises(c.ContractError, match=error):
        load_completed_review_source(options["output_root"], pair=options["pair"], trusted_runs=trusted)


def test_weighted_agreement_uses_approved_weights_and_excludes_null_scores():
    weights = AgreementWeights((0, 1, 2), ((1, .5, 0), (.5, 1, .5), (0, .5, 1)))
    original = [({"level": left}, {"level": right}) for left, right in ((0, 1), (1, 1), (2, 2), (None, 2))]
    result = _agreement(original, "level", weights)
    assert result["cohen_kappa"] == pytest.approx(4 / 7)
    assert result["percent_agreement"]["denominator"] == 3 and result["excluded_null_pairs"] == 1
    constant = _agreement([({"level": 2}, {"level": 2})], "level", None)
    assert constant["cohen_kappa"] is None and constant["na_reason"] == "chance agreement is 1"
