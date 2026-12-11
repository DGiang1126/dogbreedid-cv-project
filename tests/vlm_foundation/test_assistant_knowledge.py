"""Task 08.03 caller and published KB integration tests; no real image inputs."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import unicodedata

import pytest

from src.vlm import contracts as c
from src.vlm.assistant import AssistantAdapter, AssistantLimits, GenerationReply, InputEvidence, PreparedCall, build_prompt
from src.vlm.assistant_knowledge import (
    AssistantKnowledge, AssistantKnowledgeClient, LookupIntent, LookupKind,
    PUBLISHED_KB_V1_MANIFEST_SHA256, PUBLISHED_KB_V1_SHA256, load_assistant_knowledge,
)
from src.vlm.knowledge_base import KB_MORPHOLOGY_VERSION
from src.vlm.retrieval import render_context
from . import fixtures as f


ROOT = Path(__file__).resolve().parents[2]
POLICY = c.PolicyMode.BREED_CONTEXT_ALLOWED
RELEASE_FILES = (
    "outputs/research/vlm/task08_04/kb_publication_manifest.json",
    "outputs/research/vlm/task08_04/kb_source_approval.json",
    "outputs/research/vlm/task08_04/kb_source_review.json",
    "data/knowledge/vlm/breed_kb.json",
    "data/metadata/class_mapping.json",
    "docs/research/vlm/evidence/task08_04/Task08_04_GroupAware_KB_Design.md",
)
LIMITS = AssistantLimits(
    max_image_pixels=1_000_000, min_visual_pixels=65536, max_visual_pixels=262144,
    max_question_chars=1000, max_input_tokens=2048, max_context_tokens=512,
    max_new_tokens=512, max_answer_chars=2000, max_raw_output_bytes=65536, timeout_ms=120000,
)


@pytest.fixture(scope="module")
def release():
    return load_assistant_knowledge(ROOT, expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)


def profile(**changes):
    return replace(f.make_profile("assistant"), limits=replace(LIMITS, **changes).as_dict())


class FixtureTokenizer:
    def __init__(self, revision, count=None):
        self.tokenizer_revision = revision
        self.count = count or (lambda context: len(context.split()) + 5)
        self.calls = []

    def count_context_tokens(self, context):
        self.calls.append(context)
        return self.count(context) if context else 0


def client(release, p=None, *, tokenizer=None):
    p = p or profile()
    t = tokenizer or FixtureTokenizer(p.tokenizer_revision)
    return AssistantKnowledgeClient(release, trusted_profile=p, tokenizer=t), p, t


def bind(client_, question, intent, **changes):
    fields = {
        "image": f.make_image(), "operation": c.Operation.VQA, "question": question,
        "policy_mode": POLICY, "intent": intent, "use_kb": True,
        "offline": True, "eval_ref": f.make_eval_ref("E14-B"),
    }
    fields.update(changes)
    return client_.bind(**fields)


def named(*mentions, ids=()):
    return LookupIntent(LookupKind.NAMED_BREEDS, tuple(mentions), tuple(ids))


def checked_result(bound, p):
    c.validate_assistant_request(
        bound.request, profile=p, policy_mode=bound.scope.policy_mode, offline=bound.scope.offline,
        mapping=bound.scope.mapping, retrieval=bound.retrieval,
    )
    assert bound.retrieval is not None
    lookup = bound.retrieval.result
    assert lookup.context == bound.request.kb_context == render_context(lookup.entries)
    assert lookup.source_ids == bound.request.allowed_source_ids
    assert bound.request.context_provenance.kb_sha256 == PUBLISHED_KB_V1_SHA256
    assert bound.request.context_provenance.kb_version == "breed-kb-v1"
    assert bound.request.context_provenance.context_sha256 == hashlib.sha256(lookup.context.encode("utf-8")).hexdigest()
    return lookup


def test_loads_verified_published_release_and_vocabulary(release):
    assert release.manifest_sha256 == PUBLISHED_KB_V1_MANIFEST_SHA256
    assert release.knowledge.kb_sha256 == PUBLISHED_KB_V1_SHA256
    assert release.vocabulary_version == KB_MORPHOLOGY_VERSION
    assert len(release.mapping.names) == len(release.knowledge.data.breeds) == 30
    assert sum(len(breed.attributes) for breed in release.knowledge.data.breeds) == 95
    assert len(release.reviewed_sources) == 32
    assert not {"fci-211", "imagenet-synsets", "stanford-dogs-paper", "stanford-wordnet"} & release.reviewed_sources.keys()
    assert any(attribute.attribute_id == "breed_size" for breed in release.knowledge.data.breeds for attribute in breed.attributes)
    assert "breed_size" not in c.ATTRIBUTE_VOCABULARY_V1
    with pytest.raises(TypeError):
        AssistantKnowledge()
    with pytest.raises(TypeError):
        release.reviewed_sources["invalid"] = "untrusted"


@pytest.fixture
def copied_release(tmp_path):
    for relative in RELEASE_FILES:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    return tmp_path


@pytest.mark.parametrize("relative", RELEASE_FILES)
def test_tampered_pinned_artifact_fails_closed(copied_release, relative):
    path = copied_release / relative
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(c.ContractError) as error:
        load_assistant_knowledge(copied_release, expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)
    assert error.value.code is c.ErrorCode.HASH_MISMATCH


def test_self_derived_manifest_pin_is_not_authority(copied_release):
    path = copied_release / RELEASE_FILES[0]
    raw = path.read_bytes() + b"\n"
    path.write_bytes(raw)
    with pytest.raises(c.ContractError) as error:
        load_assistant_knowledge(copied_release, expected_manifest_sha256=hashlib.sha256(raw).hexdigest())
    assert error.value.code is c.ErrorCode.HASH_MISMATCH


def test_missing_release_artifact_not_fallback(copied_release):
    (copied_release / RELEASE_FILES[3]).unlink()
    with pytest.raises(c.ContractError) as error:
        load_assistant_knowledge(copied_release, expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)
    assert error.value.code is c.ErrorCode.INVALID_SNAPSHOT


@pytest.mark.parametrize("question,mentions,status,ids,candidates", [
    ("Siberian Husky có đặc điểm gì?", ("Siberian Husky",), c.RetrievalStatus.HIT, (2,), ()),
    ("Poodle có đặc điểm gì?", ("Poodle",), c.RetrievalStatus.AMBIGUOUS, (), (6, 7, 8)),
    ("Husky là giống nào?", ("Husky",), c.RetrievalStatus.AMBIGUOUS, (), (0, 2)),
    ("Đặc điểm Samoyed?", ("Samoyed",), c.RetrievalStatus.MISS, (), ()),
    ("American Cocker Spaniel có tai thế nào?", ("American Cocker Spaniel",), c.RetrievalStatus.MISS, (), ()),
    ("So sánh American Cocker Spaniel và English Cocker Spaniel",
     ("American Cocker Spaniel", "English Cocker Spaniel"), c.RetrievalStatus.PARTIAL_HIT, (17,), ()),
    ("So sánh Samoyed và Border Collie", ("Samoyed", "Border Collie"), c.RetrievalStatus.PARTIAL_HIT, (23,), ()),
    ("So sánh Poodle và Border Collie", ("Poodle", "Border Collie"), c.RetrievalStatus.PARTIAL_HIT, (23,), (6, 7, 8)),
])
def test_actual_release_lookup_and_full_outside_spans(release, question, mentions, status, ids, candidates):
    consumer, p, _ = client(release)
    bound = bind(consumer, question, named(*mentions))
    result = checked_result(bound, p)
    assert result.status is status
    assert result.resolved_class_ids == ids
    assert tuple(cid for row in result.per_breed for cid in row.candidate_class_ids) == candidates
    assert set(result.source_ids).issubset(release.reviewed_sources)
    if "American Cocker Spaniel" in mentions:
        assert "American Cocker Spaniel" in bound.unresolved_mentions
        assert result.per_breed[0].mention == "american cocker spaniel"
        assert result.per_breed[0].status is c.BreedLookupStatus.MISS


def test_unicode_normalization_longest_and_order(release):
    consumer, p, _ = client(release)
    question = unicodedata.normalize("NFD", "CHÓ   HUSKY SIBERIA, BORDER COLLIE và Collie")
    bound = bind(consumer, question, named("chó husky siberia", "Border Collie", "Collie"))
    result = checked_result(bound, p)
    assert result.status is c.RetrievalStatus.HIT
    assert result.resolved_class_ids == (2, 23, 21)
    assert [row.mention for row in result.per_breed] == ["chó husky siberia", "border collie", "collie"]


@pytest.mark.parametrize("question,intent,code", [
    ("Chó này có đặc điểm gì?", named("Golden Retriever"), c.ErrorCode.INVALID_INPUT),
    ("So sánh Husky và Border Collie", named("Border Collie"), c.ErrorCode.INVALID_INPUT),
    ("American Cocker Spaniel", LookupIntent(LookupKind.UNRESOLVED), c.ErrorCode.INVALID_INPUT),
    ("Husky", LookupIntent(LookupKind.IMAGE_ONLY), c.ErrorCode.INVALID_INPUT),
    ("Poodle", named("Poodle", ids=(6,)), c.ErrorCode.POLICY_BLOCKED),
    ("Siberian Husky", named("Siberian Husky", ids=(24,)), c.ErrorCode.POLICY_BLOCKED),
])
def test_caller_does_not_guess_unconfirmed_mentions_or_hidden_ids(release, question, intent, code):
    consumer, _, tokenizer = client(release)
    with pytest.raises(c.ContractError) as error:
        bind(consumer, question, intent)
    assert error.value.code is code
    assert not tokenizer.calls


def test_offline_explicit_id_allowed_only_for_unambiguous_named_phrase(release):
    consumer, p, _ = client(release)
    result = checked_result(bind(consumer, "Siberian Husky", named("Siberian Husky", ids=(2,))), p)
    assert result.resolved_class_ids == (2,)


def test_image_only_cnn_fallback_is_explicit_and_no_named_fallback(release):
    consumer, p, _ = client(release)
    cnn = c.AllowedCNNContext(status=c.CNNStatus.ACCEPT, class_id=24, canonical_name="Golden Retriever")
    runtime = {"offline": False, "eval_ref": c.MISSING, "cnn_context": cnn}
    image_bound = bind(consumer, "Giống trong ảnh có đặc điểm gì?", LookupIntent(LookupKind.IMAGE_ONLY), **runtime)
    assert image_bound.image_only
    assert checked_result(image_bound, p).resolved_class_ids == (24,)
    named_bound = bind(consumer, "Đặc điểm Doberman?", named("Doberman"), **runtime)
    assert not named_bound.image_only
    assert checked_result(named_bound, p).status is c.RetrievalStatus.MISS
    unconfirmed = bind(consumer, "Còn giống kia thì sao?", LookupIntent(LookupKind.UNRESOLVED), **runtime)
    assert checked_result(unconfirmed, p).status is c.RetrievalStatus.MISS


@pytest.mark.parametrize("status", [c.CNNStatus.E7_REJECT, c.CNNStatus.OOD_REJECT, None])
def test_runtime_reject_or_missing_cnn_cannot_enable_breed_context(release, status):
    consumer, _, tokenizer = client(release)
    cnn = None if status is None else c.AllowedCNNContext(status=status)
    with pytest.raises(c.ContractError) as error:
        bind(consumer, "Poodle", named("Poodle"), offline=False, eval_ref=c.MISSING, cnn_context=cnn)
    assert error.value.code is c.ErrorCode.POLICY_BLOCKED
    assert not tokenizer.calls


def test_observation_only_strips_cnn_class_and_never_retrieves(release):
    consumer, p, tokenizer = client(release)
    cnn = c.AllowedCNNContext(status=c.CNNStatus.ACCEPT, class_id=24, canonical_name="Golden Retriever")
    bound = bind(consumer, "Golden Retriever?", named("Golden Retriever"), policy_mode=c.PolicyMode.OBSERVATION_ONLY,
                 cnn_context=cnn)
    assert bound.request.cnn_context.class_id is c.MISSING
    assert bound.retrieval.request.cnn_context.class_id is c.MISSING
    assert not bound.retrieval.request.lookup_applicable
    assert checked_result(bound, p).status is c.RetrievalStatus.NOT_APPLICABLE
    assert not tokenizer.calls


def test_b_not_needed_keeps_pin_but_attributes_are_pre_kb(release):
    consumer, p, tokenizer = client(release)
    result = checked_result(bind(consumer, "Ảnh có màu gì?", LookupIntent(LookupKind.NOT_NEEDED)), p)
    assert result.status is c.RetrievalStatus.NOT_APPLICABLE
    attributes = bind(consumer, None, LookupIntent(LookupKind.NOT_NEEDED), operation=c.Operation.ATTRIBUTES)
    assert attributes.request.context_provenance.kb_version is None and attributes.retrieval is None
    assert not tokenizer.calls


def test_pair_common_prompt_and_context_binding(release):
    consumer, p, _ = client(release)
    question = "Bộ lông của Miniature Poodle có đặc điểm gì?"
    intent = named("Miniature Poodle")
    a = bind(consumer, question, intent, use_kb=False, eval_ref=f.make_eval_ref("E14-A"))
    b = bind(consumer, question, intent)
    assert a.retrieval is None and a.request.context_provenance.kb_version is None
    assert b.retrieval.result.status is c.RetrievalStatus.HIT
    assert b.request.allowed_source_ids == ("fci-172", "akc-poodle")
    aa, bb = build_prompt(a.request), build_prompt(b.request)
    assert (aa.system, aa.common, aa.final) == (bb.system, bb.common, bb.final)
    assert aa.kb_context == "" and bb.kb_context == b.retrieval.result.context
    with pytest.raises(c.ContractError):
        bind(consumer, question, intent, use_kb=True, eval_ref=f.make_eval_ref("E14-A"))
    with pytest.raises(c.ContractError):
        bind(consumer, question, intent, use_kb=False)
    formal = replace(f.make_eval_ref("E14-B"), run_id=f.make_eval_ref("E14-B").run_id.replace("_pilot_", "_formal_"))
    with pytest.raises(c.ContractError) as error:
        bind(consumer, question, intent, eval_ref=formal)
    assert error.value.code is c.ErrorCode.POLICY_BLOCKED


@pytest.mark.parametrize("budget", [0, 1])
def test_small_budget_preserves_resolved_miss(release, budget):
    p = profile(max_context_tokens=budget)
    consumer, _, _ = client(release, p)
    result = checked_result(bind(consumer, "Border Collie", named("Border Collie")), p)
    assert result.status is c.RetrievalStatus.MISS
    assert result.resolved_class_ids == (23,)
    assert result.per_breed[0].reason == "budget_exhausted"
    assert result.context == "" and result.source_ids == ()
    assert result.truncation.applied and result.truncation.used_tokens == 0


def test_partial_budget_keeps_whole_claim_and_sources(release):
    p = profile(max_context_tokens=2)
    tokenizer = FixtureTokenizer(p.tokenizer_revision, count=lambda context: len(context.splitlines()))
    consumer, _, _ = client(release, p, tokenizer=tokenizer)
    result = checked_result(bind(consumer, "Collie và Border Collie", named("Collie", "Border Collie")), p)
    assert result.status is c.RetrievalStatus.PARTIAL_HIT
    assert result.resolved_class_ids == (21, 23) and result.per_breed[1].reason == "budget_exhausted"
    assert result.truncation.used_tokens == 2 and result.truncation.omitted_attribute_count > 0
    assert len(result.entries) == 1 and len(result.entries[0].attributes) == 2


def test_retrieval_error_retains_b_identity(release):
    p = profile()
    def fault(_):
        raise RuntimeError("synthetic unavailable tokenizer")
    consumer, _, _ = client(release, p, tokenizer=FixtureTokenizer(p.tokenizer_revision, count=fault))
    result = checked_result(bind(consumer, "British? Siberian Husky", named("Siberian Husky")), p)
    assert result.status is c.RetrievalStatus.RETRIEVAL_ERROR and result.context == ""
    assert result.error.code is c.ErrorCode.RETRIEVAL_ERROR


def test_tokenizer_revision_must_match_profile(release):
    p = profile()
    with pytest.raises(c.ContractError):
        client(release, p, tokenizer=FixtureTokenizer("wrong revision"))


@pytest.mark.parametrize("sources,expected", [
    (("fci-172", "akc-poodle"), c.BranchOutcome.OK),
    (("fci-211",), c.BranchOutcome.INVALID_OUTPUT),
    (("fci-270",), c.BranchOutcome.INVALID_OUTPUT),
])
def test_actual_context_passes_shared_adapter_and_source_allowlist(release, sources, expected):
    consumer, p, _ = client(release)
    bound = bind(consumer, "Đặc điểm lông Miniature Poodle?", named("Miniature Poodle"))
    kb_tokens = bound.retrieval.result.truncation.used_tokens
    raw = json.dumps({
        "attributes": [], "answer_vi": "Câu trả lời giả lập dựa trên KB.", "disposition": "answered",
        "uncertainty": "unspecified", "abstention_reason": None, "source_ids": list(sources),
    }, ensure_ascii=False)
    class Backend:
        def prepare(self, request, prompt, *, profile, limits):
            assert prompt.kb_context == bound.retrieval.result.context
            return PreparedCall(object(), InputEvidence(kb_tokens + 70, kb_tokens, "a" * 64))
        def generate(self, prepared, *, profile, limits):
            return GenerationReply(raw, 1.0, 40)
    execution = AssistantAdapter(Backend(), trusted_profile=p, scope=bound.scope).execute_with_capture(bound.request, profile=p)
    assert execution.result.status is expected and execution.model_invoked
    assert execution.raw_output == raw
    if expected is c.BranchOutcome.OK:
        assert execution.result.generated.source_ids == sources
    else:
        assert execution.result.generated is c.MISSING
