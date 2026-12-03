"""Synthetic contract/adapter checks; no model, real images, or network."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.vlm import contracts as c, evidence as e
from src.vlm.assistant import (
    AssistantAdapter,
    AssistantLimits,
    AssistantScope,
    BackendFailure,
    GenerationReply,
    InputEvidence,
    PreparedCall,
    build_prompt,
    serialize_attributes,
)
from src.vlm.qwen_backend import QWEN_FILE_PINS, QWEN_MODEL, QWEN_REVISION, QwenLocalBackend, qwen_config_sha256, verify_qwen_snapshot
from . import evidence_fixtures as ef, fixtures as f, mocks as m


LIMITS = AssistantLimits(
    max_image_pixels=1_000_000, min_visual_pixels=65536, max_visual_pixels=262144,
    max_question_chars=250, max_input_tokens=100, max_context_tokens=32, max_new_tokens=80,
    max_answer_chars=120, max_raw_output_bytes=4096, timeout_ms=120000,
)
POLICY = c.PolicyMode.BREED_CONTEXT_ALLOWED


def profile(**changes):
    return replace(f.make_profile("assistant"), limits=replace(LIMITS, **changes).as_dict())


def request_for(p, *, operation=c.Operation.VQA, eval_ref=None, retrieval=None, offline=True):
    if eval_ref is None and offline:
        eval_ref = f.make_eval_ref("E14-B" if retrieval is not None else "E14-A")
    return f.make_assistant_request(
        p, operation=operation, eval_ref=eval_ref,
        retrieval=None if retrieval is None else retrieval.result,
    )


def valid_raw(operation=c.Operation.VQA, *, sources=(), observations=None, abstained=False):
    if observations is None:
        observations = (
            c.AttributeObservation(attribute_id="ear_shape", visibility=c.Visibility.UNKNOWN, value=None),
        ) if operation is not c.Operation.VQA else ()
    attributes = operation is c.Operation.ATTRIBUTES
    return c.encode_record(c.GeneratedContent(
        attributes=observations, answer_vi=None if attributes or abstained else "Câu trả lời minh họa.",
        disposition=c.Disposition.NOT_APPLICABLE if attributes else (
            c.Disposition.ABSTAINED if abstained else c.Disposition.ANSWERED
        ),
        uncertainty=c.Uncertainty.HIGH if abstained else c.Uncertainty.UNSPECIFIED,
        abstention_reason="Chưa đủ căn cứ từ ảnh." if abstained else None,
        source_ids=tuple(sources),
    )).decode("utf-8")


class ScriptedBackend:
    def __init__(
        self, raw=None, *, input_tokens=24, kb_tokens=None, generation_ms=1.0,
        output_tokens=5, prepare_failure=None, generate_failure=None,
    ):
        self.raw = valid_raw() if raw is None else raw
        self.input_tokens, self.kb_tokens = input_tokens, kb_tokens
        self.generation_ms, self.output_tokens = generation_ms, output_tokens
        self.prepare_failure, self.generate_failure = prepare_failure, generate_failure
        self.prepare_count = self.generate_count = 0
        self.prompts = []

    def prepare(self, request, prompt, *, profile, limits):
        self.prepare_count += 1
        self.prompts.append(prompt)
        if self.prepare_failure is not None:
            raise self.prepare_failure
        kb_tokens = self.kb_tokens if self.kb_tokens is not None else (8 if request.kb_context else 0)
        common_hash = f.digest((prompt.system + prompt.common + prompt.final + request.image_digest).encode("utf-8"))
        return PreparedCall(object(), InputEvidence(self.input_tokens, kb_tokens, common_hash))

    def generate(self, prepared, *, profile, limits):
        self.generate_count += 1
        if self.generate_failure is not None:
            raise self.generate_failure
        return GenerationReply(self.raw, self.generation_ms, self.output_tokens)


def adapter(backend, p=None, *, scope=None):
    p = profile() if p is None else p
    return AssistantAdapter(backend, trusted_profile=p, scope=scope or AssistantScope(POLICY, offline=True))


def validate_execution(execution, request, p, *, scope=None):
    scope = scope or AssistantScope(POLICY, offline=True)
    c.validate_assistant_result(
        execution.result, request=request, profile=p, policy_mode=scope.policy_mode,
        offline=scope.offline, mapping=scope.mapping, retrieval=scope.retrieval,
    )
    if execution.result.status is not c.BranchOutcome.OK:
        assert execution.result.generated is c.MISSING
        assert execution.result.error is not c.MISSING
    return execution


@pytest.mark.parametrize("operation", list(c.Operation))
def test_operations_use_contract_and_server_metadata(operation):
    p = profile()
    request = request_for(p, operation=operation)
    backend = ScriptedBackend(valid_raw(operation))
    consumer = adapter(backend, p)
    execution = validate_execution(consumer.execute_with_capture(request, profile=p), request, p)
    assert execution.model_invoked
    assert execution.raw_output == backend.raw
    assert execution.parse_status is e.ParseStatus.OK
    assert execution.schema_validation_status is e.SchemaValidationStatus.VALID
    assert execution.result.status is c.BranchOutcome.OK
    assert execution.result.image_digest == request.image_digest
    assert execution.result.model == p.model and execution.result.profile_id == p.profile_id
    assert execution.result.eval_ref == request.eval_ref
    assert c.decode_record(c.encode_record(execution.result), c.AssistantResult) == execution.result
    assert backend.prepare_count == backend.generate_count == 1
    assert request.eval_ref.run_id not in backend.prompts[0].common
    assert p.model.model_revision not in backend.prompts[0].common


def test_controlled_observations_all_visibility_and_abstention():
    observations = (
        c.AttributeObservation(attribute_id="ear_position", visibility=c.Visibility.OBSERVED, value="erect"),
        c.AttributeObservation(attribute_id="ear_shape", visibility=c.Visibility.UNKNOWN, value=None),
        c.AttributeObservation(attribute_id="coat_color", visibility=c.Visibility.OBSERVED, value=("black", "tan")),
        c.AttributeObservation(attribute_id="tail_shape", visibility=c.Visibility.NOT_VISIBLE, value=None),
        c.AttributeObservation(attribute_id="body_build", visibility=c.Visibility.NOT_APPLICABLE, value=None),
    )
    p = profile()
    request = request_for(p, operation=c.Operation.ATTRIBUTES_AND_VQA)
    result = adapter(ScriptedBackend(valid_raw(request.operation, observations=observations, abstained=True)), p
                     ).execute_with_capture(request, profile=p).result
    assert result.status is c.BranchOutcome.OK
    assert result.generated.attributes == observations
    assert result.generated.disposition is c.Disposition.ABSTAINED
    assert result.generated.answer_vi is None
    assert serialize_attributes(observations) == ef.serialize_attributes(observations)
    with pytest.raises(c.ContractError):
        serialize_attributes((observations[0], observations[0]))


def test_runtime_methods_do_not_expose_raw_capture():
    p = profile()
    req = request_for(p, operation=c.Operation.ATTRIBUTES, offline=False)
    backend = ScriptedBackend(valid_raw(req.operation))
    consumer = adapter(backend, p, scope=AssistantScope(POLICY))
    assert consumer.extract_attributes(req, profile=p).status is c.BranchOutcome.OK
    with pytest.raises(c.ContractError):
        consumer.answer_question(req, profile=p)
    with pytest.raises(c.ContractError, match="offline evaluator"):
        consumer.execute_with_capture(req, profile=p)
    with pytest.raises(c.ContractError):
        consumer.extract_attributes(request_for(p, offline=False), profile=p)
    assert backend.generate_count == 1


@pytest.mark.parametrize("raw", [
    "", "{}", "[]", "null", "42",
    "not JSON", "~~~json\n{}\n~~~", "```json\n{}\n```",
    "prefix {}", "{} suffix", "{", "{} {}", '{"answer_vi":1,"answer_vi":2}',
    "\ufeff{}", '{"x":NaN}', '{"x":1e1000}', '{"x":"\ud800"}',
])
def test_invalid_raw_json_and_schema_never_publish(raw):
    p = profile()
    request = request_for(p)
    execution = validate_execution(adapter(ScriptedBackend(raw), p).execute_with_capture(request, profile=p), request, p)
    assert execution.result.status is c.BranchOutcome.INVALID_OUTPUT
    assert execution.result.error.code is c.ErrorCode.INVALID_OUTPUT
    assert execution.model_invoked
    try:
        c.decode_json(raw.encode("utf-8"))
    except (UnicodeError, c.ContractError):
        expected = e.ParseStatus.INVALID_JSON if execution.raw_output is not None else e.ParseStatus.NOT_ATTEMPTED
        assert execution.parse_status is expected
        assert execution.schema_validation_status is e.SchemaValidationStatus.NOT_ATTEMPTED
    else:
        assert execution.parse_status is e.ParseStatus.OK
        assert execution.schema_validation_status is e.SchemaValidationStatus.INVALID


@pytest.mark.parametrize("update", [
    {"model": {"model_id": "fake model"}},
    {"status": "ok"},
    {"schema_version": "1.0"},
    {"uncertainty": "certain"},
    {"disposition": "not_applicable", "answer_vi": None},
    {"disposition": "answered", "answer_vi": None},
    {"disposition": "abstained", "abstention_reason": None},
    {"answer_vi": 0},
    {"source_ids": ["not-in-allowlist"]},
    {"attributes": [{"attribute_id": "breed_size", "visibility": "observed", "value": "large"}]},
    {"attributes": [{"attribute_id": "ear_shape", "visibility": "observed", "value": None}]},
    {"attributes": [{"attribute_id": "ear_shape", "visibility": "not_visible", "value": "rounded"}]},
    {"attributes": [{"attribute_id": "ear_shape", "visibility": "observed", "value": ["rounded"]}]},
    {"attributes": [{"attribute_id": "coat_color", "visibility": "observed", "value": "black"}]},
    {"attributes": [{"attribute_id": "coat_color", "visibility": "observed", "value": ["tan", "black"]}]},
    {"attributes": [{"attribute_id": "coat_color", "visibility": "observed", "value": ["black", "black"]}]},
    {"attributes": [{"attribute_id": "coat_color", "visibility": "observed", "value": []}]},
    {"attributes": [{"attribute_id": "ear_shape", "visibility": "OBSERVED", "value": "rounded"}]},
    {"attributes": [
        {"attribute_id": "ear_shape", "visibility": "unknown", "value": None},
        {"attribute_id": "ear_shape", "visibility": "not_visible", "value": None},
    ]},
])
def test_strict_shared_schema_rejects_invalid_model_fields(update):
    p = profile()
    request = request_for(p)
    raw = json.loads(valid_raw())
    raw.update(update)
    execution = adapter(ScriptedBackend(json.dumps(raw)), p).execute_with_capture(request, profile=p)
    assert execution.result.status is c.BranchOutcome.INVALID_OUTPUT
    assert execution.parse_status is e.ParseStatus.OK
    assert execution.schema_validation_status is e.SchemaValidationStatus.INVALID


def test_missing_required_field():
    p = profile()
    data = json.loads(valid_raw())
    del data["source_ids"]
    execution = adapter(ScriptedBackend(json.dumps(data)), p).execute_with_capture(request_for(p), profile=p)
    assert execution.schema_validation_status is e.SchemaValidationStatus.INVALID


def bound_retrieval(status=c.RetrievalStatus.HIT):
    knowledge = f.make_artifacts().knowledge
    lookup = replace(
        f.make_retrieval_request(knowledge),
        explicit_class_ids=(7,) if status in {c.RetrievalStatus.HIT, c.RetrievalStatus.PARTIAL_HIT} else (),
        lookup_applicable=status is not c.RetrievalStatus.NOT_APPLICABLE,
    )
    return c.validate_retrieval_result(
        f.make_retrieval_result(knowledge, status), request=lookup, knowledge=knowledge,
        token_counter=m.MockContextTokenCounter({f.CONTEXT: 8}), render_context=f.render_context,
        policy_mode=POLICY,
    )


@pytest.mark.parametrize("status", list(c.RetrievalStatus))
def test_bound_context_keeps_provenance_and_exact_slot(status):
    retrieval = bound_retrieval(status)
    p = profile()
    req_b = request_for(p, retrieval=retrieval)
    req_a = request_for(p)
    raw = valid_raw(sources=retrieval.result.source_ids)
    scope = AssistantScope(POLICY, offline=True, retrieval=retrieval)
    backend = ScriptedBackend(raw)
    execution = validate_execution(
        adapter(backend, p, scope=scope).execute_with_capture(req_b, profile=p), req_b, p, scope=scope,
    )
    assert execution.result.status is c.BranchOutcome.OK
    assert execution.result.context_provenance == req_b.context_provenance
    assert backend.prompts[0].system == build_prompt(req_a).system
    assert backend.prompts[0].common == build_prompt(req_a).common
    assert backend.prompts[0].final == build_prompt(req_a).final
    assert backend.prompts[0].kb_context == retrieval.result.context
    assert backend.prompts[0].kb_message.endswith(retrieval.result.context)
    assert execution.input_evidence.kb_tokens == retrieval.result.truncation.used_tokens
    if not retrieval.result.context:
        assert execution.result.generated.source_ids == ()


def test_context_without_trusted_binding_or_wrong_policy_never_dispatches():
    p, retrieval = profile(), bound_retrieval()
    backend = ScriptedBackend()
    with pytest.raises(c.ContractError):
        adapter(backend, p).execute(request_for(p, retrieval=retrieval), profile=p)
    bad_policy = replace(request_for(p), policy_mode=c.PolicyMode.OBSERVATION_ONLY)
    with pytest.raises(c.ContractError):
        adapter(backend, p).execute(bad_policy, profile=p)
    with pytest.raises(c.ContractError):
        adapter(backend, p).execute(request_for(p, offline=False), profile=p)
    with pytest.raises(c.ContractError):
        adapter(backend, p).execute(request_for(p), profile=replace(p, config_sha256="a" * 64))
    assert backend.prepare_count == backend.generate_count == 0


def test_vqa_without_snapshot_rejects_generated_attributes():
    p = profile()
    req = request_for(p, operation=c.Operation.VQA, offline=False)
    observations = (c.AttributeObservation(attribute_id="ear_shape", visibility=c.Visibility.UNKNOWN, value=None),)
    backend = ScriptedBackend(valid_raw(observations=observations))

    result = adapter(backend, p, scope=AssistantScope(POLICY)).execute(req, profile=p)

    assert backend.generate_count == 1
    assert result.status is c.BranchOutcome.INVALID_OUTPUT
    assert result.error.code is c.ErrorCode.INVALID_OUTPUT
    assert result.generated is c.MISSING


def test_snapshot_only_vqa_cannot_overwrite_shared_attributes():
    p = profile()
    req = request_for(p)
    observations = (c.AttributeObservation(attribute_id="ear_shape", visibility=c.Visibility.UNKNOWN, value=None),)
    req = replace(req, intermediate_attributes=observations)
    good = adapter(ScriptedBackend(valid_raw()), p).execute_with_capture(req, profile=p)
    assert good.result.status is c.BranchOutcome.OK
    assert serialize_attributes(observations).decode("utf-8") in build_prompt(req).common
    bad = adapter(ScriptedBackend(valid_raw(observations=observations)), p).execute_with_capture(req, profile=p)
    assert bad.result.status is c.BranchOutcome.INVALID_OUTPUT
    assert bad.schema_validation_status is e.SchemaValidationStatus.VALID
    with pytest.raises(c.ContractError):
        adapter(ScriptedBackend(), p).execute(
            replace(request_for(p, operation=c.Operation.ATTRIBUTES_AND_VQA), intermediate_attributes=observations),
            profile=p,
        )


@pytest.mark.parametrize("limit_change,backend_args,prepared", [
    ({"max_image_pixels": 3}, {}, False),
    ({"max_question_chars": 1}, {}, False),
    ({}, {"input_tokens": 101}, True),
    ({}, {"kb_tokens": 1}, True),
])
def test_pre_dispatch_budget_failures(limit_change, backend_args, prepared):
    p = profile(**limit_change)
    backend = ScriptedBackend(**backend_args)
    execution = adapter(backend, p).execute_with_capture(request_for(p), profile=p)
    assert execution.result.error.code is c.ErrorCode.BUDGET_EXCEEDED
    assert not execution.model_invoked and execution.raw_output is None
    assert execution.parse_status is e.ParseStatus.NOT_ATTEMPTED
    assert backend.prepare_count == int(prepared) and backend.generate_count == 0


def test_retrieval_budget_must_match_real_backend_token_count():
    p, retrieval = profile(), bound_retrieval()
    backend = ScriptedBackend(kb_tokens=9)
    scope = AssistantScope(POLICY, offline=True, retrieval=retrieval)
    execution = adapter(backend, p, scope=scope).execute_with_capture(request_for(p, retrieval=retrieval), profile=p)
    assert execution.result.error.code is c.ErrorCode.BUDGET_EXCEEDED
    assert not execution.model_invoked and backend.generate_count == 0


@pytest.mark.parametrize("limit_change,backend_args,expected_schema", [
    ({"max_raw_output_bytes": 5}, {}, e.SchemaValidationStatus.NOT_ATTEMPTED),
    ({}, {"output_tokens": 81}, e.SchemaValidationStatus.NOT_ATTEMPTED),
    ({}, {"output_tokens": 0}, e.SchemaValidationStatus.NOT_ATTEMPTED),
    ({"max_answer_chars": 5}, {}, e.SchemaValidationStatus.VALID),
])
def test_publication_limits_keep_raw_evidence(limit_change, backend_args, expected_schema):
    p = profile(**limit_change)
    execution = adapter(ScriptedBackend(**backend_args), p).execute_with_capture(request_for(p), profile=p)
    assert execution.result.status is c.BranchOutcome.INVALID_OUTPUT and execution.model_invoked
    assert execution.raw_output == valid_raw()
    assert execution.schema_validation_status is expected_schema


@pytest.mark.parametrize("stage,code,dispatched,outcome", [
    ("prepare", c.ErrorCode.TIMEOUT, False, c.BranchOutcome.TIMEOUT),
    ("prepare", c.ErrorCode.HASH_MISMATCH, False, c.BranchOutcome.UNAVAILABLE),
    ("generate", c.ErrorCode.RESOURCE_EXHAUSTED, False, c.BranchOutcome.RESOURCE_EXHAUSTED),
    ("generate", c.ErrorCode.RESOURCE_EXHAUSTED, True, c.BranchOutcome.RESOURCE_EXHAUSTED),
    ("generate", c.ErrorCode.TIMEOUT, True, c.BranchOutcome.TIMEOUT),
    ("generate", c.ErrorCode.INTERNAL_ERROR, True, c.BranchOutcome.UNAVAILABLE),
])
def test_faults_do_not_create_fake_invocations(stage, code, dispatched, outcome):
    p = profile()
    backend = ScriptedBackend(**{stage + "_failure": BackendFailure(
        code, dispatched=dispatched, raw_output="partial" if dispatched else None, generation_ms=3 if dispatched else None,
    )})
    execution = adapter(backend, p).execute_with_capture(request_for(p), profile=p)
    assert execution.result.status is outcome and execution.result.error.code is code
    assert execution.model_invoked is dispatched
    assert execution.raw_output == ("partial" if dispatched else None)
    assert execution.parse_status is e.ParseStatus.NOT_ATTEMPTED


def test_late_valid_output_is_timeout_not_success():
    p = profile()
    execution = adapter(ScriptedBackend(generation_ms=LIMITS.timeout_ms + 1), p
                        ).execute_with_capture(request_for(p), profile=p)
    assert execution.model_invoked and execution.raw_output == valid_raw()
    assert execution.result.status is c.BranchOutcome.TIMEOUT
    assert execution.parse_status is e.ParseStatus.NOT_ATTEMPTED


@pytest.mark.parametrize("raw", [valid_raw(), "```json\n{}\n```", "{}"])
def test_exact_raw_parse_states_join_contract06(raw):
    artifacts = f.make_artifacts()
    run, trusted = ef.make_run("E14-A", artifacts)
    p = profile()
    req = request_for(p, eval_ref=run.eval_ref)
    execution = adapter(ScriptedBackend(raw), p).execute_with_capture(req, profile=p)
    ok = execution.result.status is c.BranchOutcome.OK
    code = None if ok else execution.result.error.code
    record = e.E14ModelInvocation(
        eval_ref=run.eval_ref, invocation_id="synthetic-actual-dispatch", stage_type=req.operation,
        image_id=ef.IMAGE_ID, question_id=ef.QUESTION_ID, model=p.model, profile_id=p.profile_id,
        raw_output=execution.raw_output, parse_status=execution.parse_status,
        schema_validation_status=execution.schema_validation_status, terminal_outcome=execution.result.status,
        error_code=code, latency_ms=execution.generation_ms, context_provenance=req.context_provenance,
        validated_stage_output=execution.result.generated if ok else None,
        produced_attributes_sha256=None, consumed_attributes=None,
    )
    capture = e.InvocationCapture(
        request=req, profile=p, policy_mode=POLICY, raw_output=raw,
        terminal_outcome=execution.result.status, error_code=code,
        shared_inputs_sha256=execution.input_evidence.shared_inputs_sha256,
    )
    trace = ef.trace_for(run, answer=ef.StageFixture(record, capture, execution.result if ok else None))
    e.validate_e14_evidence((trace,), (record,), runs=(run,), trusted_runs={run.eval_ref: trusted},
                            captures={record.ref: capture})


def test_native_profile_and_snapshot_fail_closed(tmp_path):
    p = c.ApprovedProfile(
        profile_id="synthetic-qwen", model=QWEN_MODEL, config_sha256=qwen_config_sha256(LIMITS),
        device="cuda:0", dtype="bfloat16", tokenizer_revision=QWEN_REVISION, limits=LIMITS.as_dict(),
        approval_ref="synthetic-fixture-only",
    )
    assert qwen_config_sha256(replace(LIMITS, max_new_tokens=81)) != p.config_sha256
    with pytest.raises(c.ContractError):
        QwenLocalBackend(tmp_path, trusted_profile=replace(p, config_sha256="0" * 64))
    with pytest.raises(BackendFailure) as err:
        verify_qwen_snapshot(tmp_path)
    assert err.value.code is c.ErrorCode.MODEL_UNAVAILABLE and not err.value.dispatched
    for file in QWEN_FILE_PINS:
        (tmp_path / file).write_bytes(b"synthetic, deliberately not the approved file")
    with pytest.raises(BackendFailure) as err:
        verify_qwen_snapshot(tmp_path)
    assert err.value.code is c.ErrorCode.HASH_MISMATCH and not err.value.dispatched


def test_import_isolation_optional_native_backend():
    root = str(Path(__file__).resolve().parents[2])
    source = """
import sys
sys.path.insert(0, sys.argv[1])
from src.vlm import assistant, qwen_backend
assert not {'torch','torchvision','transformers','accelerate','PIL','numpy'}.intersection(sys.modules)
"""
    result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", source, root],
                            cwd=root, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
