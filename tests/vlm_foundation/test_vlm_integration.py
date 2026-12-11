"""Development coverage for Contract 05 using only synthetic images, KB and workers."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from threading import Event
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image, PngImagePlugin

from app import vlm_integration as vi
from src.vlm import contracts as c
from src.vlm.assistant import AssistantAdapter, AssistantLimits, GenerationReply, InputEvidence, PreparedCall
from src.vlm.assistant_knowledge import AssistantKnowledge, AssistantKnowledgeClient, LookupIntent, LookupKind
from src.vlm.zero_shot import BackendScoreOutput, ZeroShotAdapter

from . import fixtures as f, mocks

COMPARISON, ASSISTANT = c.Branch
STATUS = c.RuntimeStatus
ACCEPT, E7, OOD = c.CNNStatus
STALE, PUBLISHED = vi.PublishDisposition.STALE, vi.PublishDisposition.PUBLISHED
SECRET = "synthetic-ground-truth-field"


def image_bytes(color="red", *, format="PNG", metadata=None):
    stream = BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata is not None:
        info.add_text("annotations", metadata)
    Image.new("RGB", (4, 3), color).save(stream, format=format, pnginfo=info)
    return stream.getvalue()


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Tokenizer:
    def __init__(self, revision):
        self.tokenizer_revision = revision

    def count_context_tokens(self, context):
        return len(context.split())


@pytest.fixture
def bindings():
    artifacts = f.make_artifacts()
    encoder = f.make_profile()
    limits = AssistantLimits(
        max_image_pixels=100, min_visual_pixels=1, max_visual_pixels=100,
        max_question_chars=100, max_input_tokens=512, max_context_tokens=100,
        max_new_tokens=100, max_answer_chars=100, max_raw_output_bytes=2000, timeout_ms=1000,
    )
    assistant_profile = replace(f.make_profile("assistant"), limits=limits.as_dict())

    # Simulate the output of the trusted KB release loader. The real consumer,
    # retriever, alias resolver and validators operate on the synthetic release.
    release = object.__new__(AssistantKnowledge)
    object.__setattr__(release, "mapping", artifacts.mapping)
    object.__setattr__(release, "knowledge", artifacts.knowledge)
    knowledge = AssistantKnowledgeClient(
        release, trusted_profile=assistant_profile, tokenizer=Tokenizer(assistant_profile.tokenizer_revision),
    )
    adapter_factory = Mock(side_effect=lambda scope: mocks.MockGenerativeAssistant())
    comparison = vi.ComparisonBinding(encoder, artifacts.name, mocks.MockZeroShotClassifier(), timeout_ms=1000)
    assistant = vi.AssistantBinding(assistant_profile, knowledge, adapter_factory)
    return artifacts.mapping, comparison, assistant


def new_controller(bindings, **options):
    mapping, comparison, assistant = bindings
    return vi.IntegrationController(**{
        "mapping": mapping, "comparison": comparison, "assistant": assistant, **options,
    })


def select(controller, color="red"):
    session = controller.create_session()
    assert controller.set_image(session, image_bytes(color))
    return session


def cnn_result(ticket, status, class_id=1):
    if status is None:
        return None
    result = {
        "status": status.value, "image_digest": ticket.image.image_digest, "mode": ticket.mode.value,
        "confidence": 0.55, "name": "do not trust this name",
    }
    if status is not OOD:
        result["class_id"] = class_id
    return result


def decide(controller, session, status=ACCEPT, class_id=1):
    ticket = controller.begin_cnn(session)
    prediction = cnn_result(ticket, status, class_id)
    assert controller.complete_cnn(session, ticket, prediction)
    return prediction


def branch(controller, session, key):
    return controller.view(session).session.branch_states[key]


def fixture_reply(job, *, bindings):
    _, comparison, assistant = bindings
    if job.branch is COMPARISON:
        result = comparison.adapter.classify(job.payload, profile=comparison.profile, prompts=comparison.prompts)
    else:
        result = mocks.MockGenerativeAssistant().execute(job.payload, profile=assistant.profile)
    return c.WorkerReply(
        session_id=job.session_id, request_id=job.request_id, image_digest=job.image_digest,
        revision=job.revision, cnn_mode=job.cnn_mode, branch=job.branch, profile_id=job.profile_id, result=result,
    )


@pytest.mark.parametrize("class_id,assessment", [(1, vi.ComparisonAssessment.AGREEMENT),
                                                   (7, vi.ComparisonAssessment.DISAGREEMENT)])
def test_explicit_comparison_uses_canonical_ids_and_preserves_cnn(bindings, class_id, assessment):
    controller = new_controller(bindings)
    session = select(controller)
    prediction = decide(controller, session, class_id=class_id)
    baseline = controller.view(session).session.cnn_decision
    assert controller.run_next("cpu") is None
    assert controller.request_comparison(session).status is STATUS.PENDING
    assert controller.run_next("cpu") is PUBLISHED
    view = controller.view(session)
    result = view.session.branch_states[COMPARISON].model_result
    assert result.top1_class_id == 1 and result.calibrated is False
    assert view.comparison is assessment and view.session.cnn_decision == baseline
    assert prediction["confidence"] == 0.55 and prediction["class_id"] == class_id


@pytest.mark.parametrize("decision,cnn_state,comparison_status", [
    (E7, c.CNNState.DECIDED, STATUS.PENDING),
    (OOD, c.CNNState.DECIDED, STATUS.DISABLED),
    (None, c.CNNState.ERROR, STATUS.DISABLED),
    ("skip", c.CNNState.NOT_RUN, STATUS.DISABLED),
])
def test_cnn_policy_keeps_nonaccept_assistant_observation_only(bindings, decision, cnn_state, comparison_status):
    jobs = []
    worker = Mock(side_effect=lambda job: jobs.append(job) or fixture_reply(job, bindings=bindings))
    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    if decision != "skip":
        decide(controller, session, decision)
    before = controller.view(session)
    assert before.session.cnn_decision.state is cnn_state
    assert bool(before.cnn_notice_vi) == (cnn_state is not c.CNNState.DECIDED)
    assert controller.request_comparison(session).status is comparison_status
    if decision is E7:
        assert controller.run_next("cpu") is PUBLISHED
        view = controller.view(session)
        assert view.comparison is vi.ComparisonAssessment.REFERENCE_ONLY
        assert view.session.branch_states[COMPARISON].controller_response_vi is not c.MISSING
    count = len(jobs)
    blocked = controller.ask_assistant(session, "Ảnh này là giống chó gì?")
    assert blocked.status is STATUS.DISABLED and blocked.error.code is c.ErrorCode.POLICY_BLOCKED
    assert blocked.controller_response_vi != c.MISSING
    assert controller.run_next("cpu") is None and len(jobs) == count

    assert controller.ask_assistant(session, "Mô tả ảnh này?").status is STATUS.PENDING
    assert controller.run_next("cpu") is PUBLISHED
    job = jobs[-1]
    query = job.payload
    assert query.operation is c.Operation.ATTRIBUTES
    assert query.policy_mode is c.PolicyMode.OBSERVATION_ONLY
    assert query.question is None and query.intermediate_attributes is None
    assert query.kb_context == "" and query.allowed_source_ids == ()
    assert query.cnn_context is None or query.cnn_context.class_id is c.MISSING
    result = branch(controller, session, ASSISTANT).model_result
    assert result.generated.answer_vi is None and result.generated.source_ids == ()
    assert controller.view(session).session.cnn_decision == before.session.cnn_decision


@pytest.mark.parametrize("raw", [
    pytest.param(b"truncated", id="malformed"),
    pytest.param(b"", id="empty"),
    pytest.param(b"x" * (10 * 1024 * 1024 + 1), id="too-many-bytes"),
    pytest.param(image_bytes(format="GIF"), id="unsupported-format"),
])
def test_invalid_image_prevents_cnn_and_worker_dispatch(bindings, raw):
    worker = Mock()
    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    assert not controller.set_image(session, raw)
    assert controller.view(session).session.image_digest is None
    with pytest.raises(c.ContractError, match="validated image"):
        controller.begin_cnn(session)
    assert controller.request_comparison(session).error.code is c.ErrorCode.INVALID_INPUT
    assert controller.ask_assistant(session).error.code is c.ErrorCode.INVALID_INPUT
    assert controller.run_next("cpu") is None
    worker.assert_not_called()


def test_cnn_ticket_is_bound_to_live_session_mode_and_digest(bindings):
    controller = new_controller(bindings)
    first, second = select(controller), select(controller)
    ticket = controller.begin_cnn(first)
    correct = cnn_result(ticket, ACCEPT)
    assert not controller.complete_cnn(second, ticket, correct)
    assert not controller.complete_cnn(first, ticket, dict(correct, image_digest="a" * 64))
    assert not controller.complete_cnn(first, ticket, dict(correct, mode="fit"))
    controller.set_mode(first, c.CNNMode.FIT)
    assert not controller.complete_cnn(first, ticket, correct)
    assert controller.begin_cnn(first).mode is c.CNNMode.FIT
    decide(controller, first)
    assert not controller.complete_cnn(first, ticket, correct)
    assert controller.view(second).session.cnn_decision.state is c.CNNState.NOT_RUN


def test_session_state_and_image_are_isolated_even_for_identical_uploads(bindings):
    worker = Mock(side_effect=lambda job: fixture_reply(job, bindings=bindings))
    controller = new_controller(bindings, worker=worker)
    first, second = select(controller), select(controller)
    for handle in (first, second):
        decide(controller, handle)
        controller.request_comparison(handle)
    assert controller.run_next("cpu") is PUBLISHED
    before = controller.view(first).session
    assert branch(controller, second, COMPARISON).status is STATUS.PENDING
    assert controller.run_next("cpu") is PUBLISHED
    one, two = (call.args[0] for call in worker.call_args_list)
    assert one.session_id != two.session_id and one.image_digest == two.image_digest
    assert one.payload.image is not two.payload.image
    controller.clear(first)
    assert before.branch_states[COMPARISON].status is STATUS.OK
    with pytest.raises(TypeError):
        before.branch_states[COMPARISON] = vi._DISABLED
    assert branch(controller, second, COMPARISON).status is STATUS.OK
    with pytest.raises(KeyError):
        controller.ask_assistant(one.session_id)
    with pytest.raises(KeyError):
        controller.ask_assistant(vi.SessionHandle())


@pytest.mark.parametrize("key", ["session_id", "request_id", "image_digest", "revision", "cnn_mode", "branch", "profile_id"])
def test_reply_identity_mismatch_is_stale(bindings, key):
    clock = Clock()

    def worker(job):
        valid = fixture_reply(job, bindings=bindings)
        changes = {
            "session_id": "wrong", "request_id": "wrong", "revision": job.revision + 1,
            "cnn_mode": c.CNNMode.FIT, "image_digest": "a" * 64, "profile_id": "unknown",
        }
        if key == "branch":
            payload = f.make_assistant_request(bindings[2].profile)
            payload = replace(payload, image=job.payload.image, image_digest=job.image_digest,
                              profile_id=job.profile_id)
            result = mocks.MockGenerativeAssistant().execute(payload, profile=bindings[1].profile)
            return replace(valid, branch=ASSISTANT, result=result)
        if key in ("image_digest", "profile_id"):
            valid = replace(valid, result=replace(valid.result, **{key: changes[key]}), **{key: changes[key]})
            return valid
        return replace(valid, **{key: changes[key]})

    controller = new_controller(bindings, worker=worker, clock=clock)
    session = select(controller)
    decide(controller, session)
    submitted = controller.request_comparison(session)
    assert controller.run_next("cpu") is STALE
    view = branch(controller, session, COMPARISON)
    assert view.request_id == submitted.request_id and view.model_result is c.MISSING
    clock.now = 1.0
    assert branch(controller, session, COMPARISON).status is STATUS.TIMEOUT


@pytest.mark.parametrize("change", ["clear", "replace", "mode", "cnn", "close"])
def test_inflight_reply_is_stale_after_lifecycle_change(bindings, change):
    started, release = Event(), Event()

    def worker(job):
        started.set()
        assert release.wait(5)
        return fixture_reply(job, bindings=bindings)

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    controller.ask_assistant(session)
    with ThreadPoolExecutor() as pool:
        task = pool.submit(controller.run_next, "cpu")
        try:
            assert started.wait(5)
            if change == "clear":
                controller.clear(session)
            elif change == "replace":
                # The upload name is irrelevant. A second upload supplies current bytes.
                old_digest = controller.view(session).session.image_digest
                assert controller.set_image(session, image_bytes("blue"))
                assert controller.view(session).session.image_digest != old_digest
            elif change == "mode":
                controller.set_mode(session, c.CNNMode.FIT)
            elif change == "cnn":
                decide(controller, session, E7)
            else:
                controller.close_session(session)
        finally:
            release.set()
        assert task.result(timeout=5) is STALE
    assert controller.run_next("cpu") is None
    if change != "close":
        assert branch(controller, session, COMPARISON).status is STATUS.DISABLED
        assert branch(controller, session, ASSISTANT).status is STATUS.DISABLED
    else:
        with pytest.raises(KeyError):
            controller.view(session)


def test_slow_image_decode_cannot_restore_cleared_or_replaced_upload(bindings, monkeypatch):
    controller = new_controller(bindings)
    session = select(controller)
    original = vi._decode_upload
    red, green = image_bytes(), image_bytes("green")
    started, release = Event(), Event()

    def decode(raw):
        if raw == red:
            started.set()
            assert release.wait(5)
        return original(raw)

    monkeypatch.setattr(vi, "_decode_upload", decode)
    with ThreadPoolExecutor() as pool:
        stale = pool.submit(controller.set_image, session, red)
        try:
            assert started.wait(5)
            controller.clear(session)
            assert controller.set_image(session, green)
        finally:
            release.set()
        assert stale.result(timeout=5) is False
    assert controller.view(session).session.image_digest == f.digest(green)


def test_latest_question_is_independent_of_comparison_and_old_replies_cannot_win(bindings):
    started, release = Event(), Event()
    replies = []

    def worker(job):
        reply = fixture_reply(job, bindings=bindings)
        if len(replies) == 1:
            started.set()
            assert release.wait(5)
        replies.append(reply)
        return reply

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    comparison = controller.request_comparison(session)
    assert controller.run_next("cpu") is PUBLISHED
    old = controller.ask_assistant(session, "Mô tả ảnh này?")
    with ThreadPoolExecutor() as pool:
        task = pool.submit(controller.run_next, "cpu")
        try:
            assert started.wait(5)
            before = controller.view(session).session.revision
            new = controller.ask_assistant(session, "Tai có nhìn rõ không?")
            assert old.request_id != new.request_id
            assert controller.view(session).session.revision == before
            assert branch(controller, session, COMPARISON).request_id == comparison.request_id
            assert branch(controller, session, COMPARISON).status is STATUS.OK
        finally:
            release.set()
        assert task.result(timeout=5) is STALE
    assert controller.run_next("cpu") is PUBLISHED
    assert branch(controller, session, ASSISTANT).request_id == new.request_id


def test_duplicate_and_out_of_order_worker_replies_do_not_publish(bindings):
    replies = []

    def worker(job):
        reply = fixture_reply(job, bindings=bindings)
        replies.append(reply)
        return reply if len(replies) != 3 else replies[0]

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    for _ in range(2):
        recent = controller.request_comparison(session)
        assert controller.run_next("cpu") is PUBLISHED
        assert branch(controller, session, COMPARISON).request_id == recent.request_id

    newest = controller.request_comparison(session)
    assert controller.run_next("cpu") is STALE
    assert branch(controller, session, COMPARISON).request_id == newest.request_id
    assert branch(controller, session, COMPARISON).model_result is c.MISSING


def test_atomic_validate_and_publish_with_concurrent_clear(bindings, monkeypatch):
    controller = new_controller(bindings)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    original = controller._validate_result
    entered, release, clearing, cleared = Event(), Event(), Event(), Event()

    def validate(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    def clear():
        clearing.set()
        controller.clear(session)
        cleared.set()

    monkeypatch.setattr(controller, "_validate_result", validate)
    with ThreadPoolExecutor(max_workers=2) as pool:
        publish = pool.submit(controller.run_next, "cpu")
        try:
            assert entered.wait(5)
            selection = pool.submit(clear)
            assert clearing.wait(5) and not cleared.wait(0.05)
        finally:
            release.set()
        assert publish.result(timeout=5) is PUBLISHED
        selection.result(timeout=5)
    assert branch(controller, session, COMPARISON).status is STATUS.DISABLED


def test_timeout_keeps_execution_slot_and_deadline_includes_queue(bindings):
    clock = Clock()
    started, release = Event(), Event()
    jobs = []

    def worker(job):
        jobs.append(job)
        if len(jobs) == 1:
            started.set()
            assert release.wait(5)
        return fixture_reply(job, bindings=bindings)

    mapping, comparison, assistant = bindings
    # Production candidates spell the same GPU differently.
    bindings = (
        mapping, replace(comparison, profile=replace(comparison.profile, device="cuda")),
        replace(assistant, profile=replace(assistant.profile, device="cuda:0")),
    )
    controller = new_controller(bindings, worker=worker, clock=clock)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    controller.ask_assistant(session)
    with ThreadPoolExecutor() as pool:
        task = pool.submit(controller.run_next, "cuda")
        try:
            assert started.wait(5)
            assert branch(controller, session, COMPARISON).status is STATUS.RUNNING
            clock.now = 1.0
            assert branch(controller, session, COMPARISON).status is STATUS.TIMEOUT
            assert branch(controller, session, ASSISTANT).status is STATUS.TIMEOUT
            later = controller.ask_assistant(session)
            assert later.status is STATUS.PENDING
            assert controller.run_next("cuda:0") is None and len(jobs) == 1
            assert controller.view(session).session.cnn_decision.status is ACCEPT
        finally:
            release.set()
        assert task.result(timeout=5) is STALE
    clock.now = 1.25
    assert controller.run_next("cuda:0") is PUBLISHED
    assert jobs[-1].remaining_budget_ms == 750
    assert branch(controller, session, COMPARISON).status is STATUS.TIMEOUT


def test_bounded_queue_is_independent_per_branch_and_reclaims_cancelled_jobs(bindings):
    controller = new_controller(bindings, queue_limit=1)
    first, second = select(controller), select(controller)
    for handle in (first, second):
        decide(controller, handle)
    assert controller.request_comparison(first).status is STATUS.PENDING
    assert controller.request_comparison(second).status is STATUS.BUSY
    assert controller.ask_assistant(second).status is STATUS.PENDING
    assert controller.ask_assistant(first).status is STATUS.BUSY
    controller.clear(first)
    assert controller.request_comparison(second).status is STATUS.PENDING
    assert controller.run_next("cpu") is PUBLISHED
    assert branch(controller, second, ASSISTANT).status is STATUS.OK
    assert branch(controller, second, COMPARISON).status is STATUS.PENDING
    assert controller.run_next("cpu") is PUBLISHED


@pytest.mark.parametrize("failure,status", [(MemoryError, STATUS.RESOURCE_EXHAUSTED),
                                         (ImportError, STATUS.UNAVAILABLE), (TimeoutError, STATUS.TIMEOUT)])
def test_worker_failure_isolated_from_cnn_and_other_branch(bindings, failure, status):
    def worker(job):
        if job.branch is COMPARISON:
            raise failure("private model path")
        return fixture_reply(job, bindings=bindings)

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    before = controller.view(session).session.cnn_decision
    controller.request_comparison(session)
    controller.ask_assistant(session)
    assert controller.run_next("cpu") is PUBLISHED
    result = branch(controller, session, COMPARISON)
    assert result.status is status and result.model_result is c.MISSING
    assert "private model path" not in result.error.message_vi
    assert controller.run_next("cpu") is PUBLISHED
    assert branch(controller, session, ASSISTANT).status is STATUS.OK
    assert controller.view(session).session.cnn_decision == before


def test_missing_optional_bindings_are_unavailable_and_do_not_change_cnn(bindings):
    controller = new_controller(bindings, comparison=None, assistant=None)
    session = select(controller)
    decide(controller, session)
    assert controller.request_comparison(session).status is STATUS.UNAVAILABLE
    assert controller.ask_assistant(session).status is STATUS.UNAVAILABLE
    assert controller.run_next("cpu") is None
    assert controller.view(session).session.cnn_decision.status is ACCEPT


@pytest.mark.parametrize("corrupt", ["nan", "mapping", "model", "rank", "envelope"])
def test_invalid_results_are_rejected_without_a_model_projection(bindings, corrupt):
    def worker(job):
        reply = fixture_reply(job, bindings=bindings)
        if corrupt == "envelope":
            return {"result": reply.result}
        if corrupt == "mapping":
            return replace(reply, result=replace(reply.result, mapping_sha256="b" * 64))
        if corrupt == "model":
            return replace(reply, result=replace(reply.result, model=bindings[2].profile.model))
        if corrupt == "rank":
            object.__setattr__(reply.result, "top1_class_id", 29)
        else:
            object.__setattr__(reply.result, "scores", (float("nan"),) * 30)
        return reply

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    assert controller.run_next("cpu") is PUBLISHED
    state = branch(controller, session, COMPARISON)
    assert state.status is STATUS.INVALID_OUTPUT and state.model_result is c.MISSING


@pytest.mark.parametrize("question,status", [
    ("Tra cứu giống outside breed", c.RetrievalStatus.MISS),
    ("Tra cứu giống shared fixture alias", c.RetrievalStatus.AMBIGUOUS),
])
def test_kb_miss_and_ambiguous_are_controller_responses_without_model_dispatch(bindings, question, status):
    controller = new_controller(bindings)
    session = select(controller)
    decide(controller, session)
    controller.ask_assistant(session, question)
    assert controller.run_next("cpu") is PUBLISHED
    view = controller.view(session)
    result = view.session.branch_states[ASSISTANT]
    assert view.retrieval_status is status and result.status is STATUS.DISABLED
    assert result.controller_response_vi is not c.MISSING and result.model_result is c.MISSING
    bindings[2].adapter_for_scope.assert_not_called()


@pytest.mark.parametrize("answer_sources,expected", [
    (("fixture-source-7",), STATUS.OK),
    (("fixture-source-9",), STATUS.INVALID_OUTPUT),
    (("outside",), STATUS.INVALID_OUTPUT),
])
def test_kb_hit_binds_cnn_and_citations_to_retrieved_sources(bindings, answer_sources, expected):
    calls = []

    def worker(job):
        calls.append(job)
        reply = fixture_reply(job, bindings=bindings)
        return replace(reply, result=replace(reply.result, generated=replace(
            reply.result.generated, source_ids=answer_sources,
        )))

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session, class_id=7)
    controller.ask_assistant(session, "Đây là giống chó gì?")
    assert controller.run_next("cpu") is PUBLISHED
    query = calls[0].payload
    assert query.cnn_context.class_id == 7 and query.cnn_context.canonical_name == f.CANONICAL_NAMES[7]
    assert query.allowed_source_ids == ("fixture-source-7",) and "fixture-source-7" in query.kb_context
    assert query.policy_mode is c.PolicyMode.BREED_CONTEXT_ALLOWED
    view = controller.view(session)
    assert view.retrieval_status is c.RetrievalStatus.HIT
    state = view.session.branch_states[ASSISTANT]
    assert state.status is expected
    if expected is STATUS.OK:
        assert state.model_result.generated.source_ids == answer_sources
    else:
        assert state.model_result is c.MISSING


def test_observation_reply_with_free_text_is_rejected(bindings):
    def worker(job):
        reply = fixture_reply(job, bindings=bindings)
        return replace(reply, result=replace(reply.result, generated=replace(
            reply.result.generated, disposition=c.Disposition.ANSWERED, answer_vi="Breed guess",
        )))

    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session, OOD)
    controller.ask_assistant(session)
    assert controller.run_next("cpu") is PUBLISHED
    state = branch(controller, session, ASSISTANT)
    assert state.status is STATUS.INVALID_OUTPUT and state.model_result is c.MISSING


def test_accept_general_vqa_has_no_kb_or_breed_id_and_unresolved_lookup_clarifies(bindings):
    worker = Mock(side_effect=lambda job: fixture_reply(job, bindings=bindings))
    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    controller.ask_assistant(session, "Tai có nhìn rõ không?")
    assert controller.run_next("cpu") is PUBLISHED
    query = worker.call_args.args[0].payload
    assert query.operation is c.Operation.ATTRIBUTES_AND_VQA
    assert query.cnn_context.class_id is c.MISSING and query.allowed_source_ids == ()
    assert controller.view(session).retrieval_status is c.RetrievalStatus.NOT_APPLICABLE
    controller.ask_assistant(session, "Hãy cho biết giống chó phù hợp.")
    assert controller.run_next("cpu") is PUBLISHED
    assert worker.call_count == 1
    assert branch(controller, session, ASSISTANT).controller_response_vi is not c.MISSING


def test_runtime_rejects_unconfirmed_explicit_breed_ids(bindings):
    intent = lambda question: LookupIntent(LookupKind.NAMED_BREEDS, explicit_class_ids=(7,))
    controller = new_controller(bindings, lookup_intent=intent)
    session = select(controller)
    decide(controller, session)
    controller.ask_assistant(session, "Có gì trong ảnh?")
    assert controller.run_next("cpu") is PUBLISHED
    assert branch(controller, session, ASSISTANT).model_result is c.MISSING
    bindings[2].adapter_for_scope.assert_not_called()


def test_real_adapters_run_through_mock_encoder_and_generation(bindings):
    mapping, comparison, assistant = bindings
    encoder = Mock()
    encoder.score_image.return_value = BackendScoreOutput(f.TIED_SCORES, c.ScoreType.LOGIT, False)
    backend = Mock()
    backend.prepare.return_value = PreparedCall(object(), InputEvidence(50, 0, "a" * 64))
    backend.generate.return_value = GenerationReply(f.json_bytes({
        "attributes": [], "answer_vi": "Ảnh có tai nhìn rõ.", "disposition": "answered",
        "uncertainty": "low", "abstention_reason": None, "source_ids": [],
    }).decode(), 1, 12)
    controller = new_controller(
        bindings,
        comparison=replace(comparison, adapter=ZeroShotAdapter(encoder)),
        assistant=replace(assistant, adapter_for_scope=lambda scope: AssistantAdapter(
            backend, trusted_profile=assistant.profile, scope=scope,
        )),
    )
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    controller.ask_assistant(session, "Tai có nhìn rõ không?")
    assert controller.run_next("cpu") is PUBLISHED
    assert controller.run_next("cpu") is PUBLISHED
    assert branch(controller, session, COMPARISON).status is STATUS.OK
    assert branch(controller, session, ASSISTANT).status is STATUS.OK
    encoder.score_image.assert_called_once()
    backend.generate.assert_called_once()


def test_byte_only_boundary_never_opens_protected_paths_or_passes_annotations(bindings, tmp_path, monkeypatch):
    paths = [
        tmp_path / "official_test" / "image.png",
        tmp_path / "protected_bundle" / "model.png",
        tmp_path / "scorer_only" / "image.png",
        tmp_path / "unapproved" / "image.png",
        tmp_path / "uploads" / ".." / "image.png",
    ]
    raw = image_bytes(metadata=SECRET)
    assert SECRET.encode() in raw
    jobs = []

    def worker(job):
        jobs.append(job)
        image = job.payload.image
        assert (image.width, image.height) == (4, 3)
        assert image.pixels == bytes((255, 0, 0)) * 12 and image.image_digest == f.digest(raw)
        assert SECRET not in repr(job)
        assert not hasattr(job, "cnn_decision") and job.payload.eval_ref is c.MISSING
        return fixture_reply(job, bindings=bindings)

    controller = new_controller(bindings, worker=worker)
    session = controller.create_session()
    original_open = Image.open
    seen = []

    def tripwire(source, *args, **kwargs):
        assert isinstance(source, BytesIO), "attempt to open an unauthorized image source"
        seen.append(source)
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", tripwire)
    monkeypatch.setattr(Path, "open", Mock(side_effect=AssertionError("attempt to open a path")))
    for path in paths:
        assert not controller.set_image(session, path)
        assert not controller.set_image(session, str(path))
        assert controller.ask_assistant(session).status is STATUS.DISABLED
    assert not controller.set_image(session, {"image": raw, "expected_answer": SECRET})
    assert controller.run_next("cpu") is None and not jobs and not seen
    assert controller.set_image(session, raw)
    decide(controller, session)
    controller.ask_assistant(session)
    controller.request_comparison(session)
    assert controller.run_next("cpu") is PUBLISHED
    assert controller.run_next("cpu") is PUBLISHED
    assert len(jobs) == 2 and len(seen) == 1



def test_deadline_is_rechecked_after_result_validation(bindings, monkeypatch):
    clock = Clock()
    controller = new_controller(bindings, clock=clock)
    session = select(controller)
    decide(controller, session)
    controller.request_comparison(session)
    validate = controller._validate_result

    def validate_at_deadline(*args):
        validate(*args)
        clock.now = 1.0

    monkeypatch.setattr(controller, "_validate_result", validate_at_deadline)
    assert controller.run_next("cpu") is STALE
    state = branch(controller, session, COMPARISON)
    assert state.status is STATUS.TIMEOUT and state.model_result is c.MISSING


def test_clear_during_kb_preparation_prevents_worker_dispatch(bindings, monkeypatch):
    entered, release = Event(), Event()
    worker = Mock()
    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session)
    controller.ask_assistant(session, "Đây là giống chó gì?")
    client = bindings[2].knowledge
    bind = client.bind

    def prepare(**kwargs):
        entered.set()
        assert release.wait(5)
        return bind(**kwargs)

    monkeypatch.setattr(client, "bind", prepare)
    with ThreadPoolExecutor() as pool:
        task = pool.submit(controller.run_next, "cpu")
        try:
            assert entered.wait(5)
            controller.clear(session)
        finally:
            release.set()
        assert task.result(timeout=5) is STALE
    worker.assert_not_called()
    assert branch(controller, session, ASSISTANT).status is STATUS.DISABLED


def test_oversize_dimensions_are_rejected_before_decode(bindings, monkeypatch):
    raw = image_bytes()
    opener = MagicMock()
    image = opener.return_value.__enter__.return_value
    image.width, image.height = 5000, 5001
    monkeypatch.setattr(Image, "open", opener)
    controller = new_controller(bindings)
    session = controller.create_session()
    assert not controller.set_image(session, raw)
    image.convert.assert_not_called()
    assert branch(controller, session, COMPARISON).error.code is c.ErrorCode.INVALID_INPUT


def test_named_kb_lookup_uses_confirmed_name_not_the_cnn_class(bindings):
    worker = Mock(side_effect=lambda job: fixture_reply(job, bindings=bindings))
    controller = new_controller(bindings, worker=worker)
    session = select(controller)
    decide(controller, session, class_id=1)
    controller.ask_assistant(session, "Tra cứu giống Miniature Poodle?")
    assert controller.run_next("cpu") is PUBLISHED
    query = worker.call_args.args[0].payload
    assert query.cnn_context.class_id is c.MISSING
    assert query.allowed_source_ids == ("fixture-source-7",)
    assert controller.view(session).retrieval_status is c.RetrievalStatus.HIT


def test_controller_import_does_not_import_optional_or_cnn_dependencies():
    code = """
import sys
from importlib.abc import MetaPathFinder

class Guard(MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"torch", "torchvision", "transformers", "gradio", "PIL", "huggingface_hub"}:
            raise RuntimeError(fullname)

sys.meta_path.insert(0, Guard())
from app.vlm_integration import IntegrationController
assert "app.inference_service" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
