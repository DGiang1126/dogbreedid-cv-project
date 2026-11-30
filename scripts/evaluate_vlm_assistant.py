"""Run a local development pilot or check the paired E14 configuration.

The pilot CLI requires explicit confirmation for the exact pinned development
cohort. The approved formal evaluator is called through
scripts.evaluate_vlm_assistant_formal.run_formal_pair with trusted scope inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vlm import contracts as c, evidence as e  # noqa: E402
from src.vlm.assistant import AssistantAdapter, AssistantLimits, BackendFailure, build_prompt, serialize_attributes  # noqa: E402
from src.vlm.assistant_knowledge import AssistantKnowledgeClient, LookupIntent, LookupKind, load_assistant_knowledge  # noqa: E402
from src.vlm.pilot_assistant import (PilotCorpus, digest, execution_questions_bytes, load_local_pilot_corpus,
    require, restrict_local_pilot_corpus)  # noqa: E402
from src.vlm.qwen_backend import QWEN_MODEL, QWEN_REVISION, NATIVE_VERSIONS, QwenLocalBackend, qwen_config_sha256  # noqa: E402
from src.vlm.structured_output import schema_sha256  # noqa: E402


CONFIG_PATH = ROOT / "configs/experiments/e14_pilot40.json"
PILOT_SCOPE = "task08.03-local-pilot40-only"
SERIOUS = {c.ErrorCode.HASH_MISMATCH, c.ErrorCode.MAPPING_MISMATCH, c.ErrorCode.INVALID_SNAPSHOT,
           c.ErrorCode.TOKEN_TRUNCATION, c.ErrorCode.MODEL_UNAVAILABLE, c.ErrorCode.RESOURCE_EXHAUSTED,
           c.ErrorCode.POLICY_BLOCKED, c.ErrorCode.INTERNAL_ERROR}
PIPELINES = ("single_pass", "multi_pass")
VARIANTS = ("A", "B")


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def obj(record):
    return c.decode_json(c.encode_record(record))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def append_json(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
    with path.open("ab") as handle:
        handle.write(data)
        handle.flush()


def append_record(path, record):
    data = c.encode_record(record)
    require(e.decode_evidence_record(data) == record, "evidence serialization round-trip mismatch")
    with path.open("ab") as handle:
        handle.write(data + b"\n")
        handle.flush()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(json_bytes(value))
    temp.replace(path)


def new_ref(variant, phase="pilot"):
    require(variant in VARIANTS and phase in ("pilot", "exploratory"), "only development run IDs allowed")
    experiment = "E14-" + variant
    return c.EvalRef(experiment_id=experiment, run_id=f"{experiment}_{phase}_{stamp()}_{uuid4()}")


def load_config():
    raw = CONFIG_PATH.read_bytes()
    config = c.decode_json(raw)
    require(config["phase"] == "pilot" and config["state"] == "local_development_candidate_not_formal_lock",
            "pilot-only config required", c.ErrorCode.POLICY_BLOCKED)
    require(config["restrictions"] == {
        "requires_explicit_local_development_scope_confirmation": True, "formal_enabled": False,
        "official_test_enabled": False, "read_scorer_records_in_evaluator": False, "train_or_finetune": False,
    } and config["cnn_context"] is None and config["batch_size"] == config["concurrency"] == 1,
            "config attempts to change development scope", c.ErrorCode.POLICY_BLOCKED)
    require(config["image_count"] == 40 and config["questions_per_image"] == 3 and config["design"]["max_model_invocations"] == 520,
            "unexpected pilot-40 design")
    limits = AssistantLimits(**config["limits"])
    require(config["model_id"] == QWEN_MODEL.model_id and config["model_revision"] == QWEN_REVISION
            and config["profile_config_sha256"] == qwen_config_sha256(limits), "pilot model or profile changed", c.ErrorCode.HASH_MISMATCH)
    profile = c.ApprovedProfile(profile_id="qwen3vl-pilot40-local-v8", model=QWEN_MODEL,
        tokenizer_revision=QWEN_REVISION, config_sha256=config["profile_config_sha256"],
        device=config["device"], dtype=config["dtype"], limits=limits.as_dict(), approval_ref=PILOT_SCOPE)
    return raw, config, profile, limits


@dataclass
class Journal:
    pipeline: str
    variant: str
    root: Path
    provenance: e.RunProvenance
    invocations: list[e.E14ModelInvocation] = field(default_factory=list)
    traces: list[e.VqaOutputTrace] = field(default_factory=list)
    captures: dict[e.InvocationRef, e.InvocationCapture] = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)

    @property
    def ref(self):
        return self.provenance.eval_ref

    def append_attempt(self, row):
        self.attempts.append(row)
        append_json(self.root / "attempts.ndjson", row)

    def append_trace(self, trace):
        self.traces.append(trace)
        append_record(self.root / "vqa_traces.ndjson", trace)

    def append_invocation(self, invocation, capture, metadata):
        self.invocations.append(invocation)
        self.captures[invocation.ref] = capture
        append_record(self.root / "invocations.ndjson", invocation)
        append_json(self.root / "capture_metadata.ndjson", metadata)


@dataclass(frozen=True)
class ScheduleEntry:
    bound: object | None
    error: c.ErrorCode | None
    bind_ms: float
    preflight_ms: float
    evidence: object | None


@dataclass(frozen=True)
class Attempt:
    outcome: c.BranchOutcome | None
    result: c.AssistantResult | None
    raw: str | None
    invocation: e.E14ModelInvocation | None
    reason: c.ErrorCode | None
    retrieval_status: c.RetrievalStatus
    metrics: dict


def prep(bind, backend, profile, limits, eval_ref, projection, policy, intent, attributes):
    bound = None
    measured_bind = 0.0
    measured_prep = 0.0
    begin = perf_counter()
    try:
        bound = bind(image=projection.image, operation=projection.operation, question=projection.question,
            policy_mode=policy, intent=intent, use_kb=eval_ref.experiment_id == "E14-B", cnn_context=None,
            intermediate_attributes=attributes, eval_ref=eval_ref, offline=True)
        measured_bind = (perf_counter() - begin) * 1000
        begin = perf_counter()
        prepared = backend.prepare(bound.request, build_prompt(bound.request), profile=profile, limits=limits)
        measured_prep = (perf_counter() - begin) * 1000
        require(prepared.evidence.input_tokens <= limits.max_input_tokens and prepared.evidence.kb_tokens <= limits.max_context_tokens,
                "preflight token budget exceeded", c.ErrorCode.BUDGET_EXCEEDED)
        return ScheduleEntry(bound, None, measured_bind, measured_prep, prepared.evidence)
    except (BackendFailure, c.ContractError) as exc:
        code = exc.code
    except MemoryError:
        code = c.ErrorCode.RESOURCE_EXHAUSTED
    if bound is None:
        measured_bind = (perf_counter() - begin) * 1000
    else:
        measured_prep = (perf_counter() - begin) * 1000
    return ScheduleEntry(bound, code, measured_bind, measured_prep, None)


def make_trace(journal, image_id, question_id, attempt, extraction=None):
    # Contract 06 represents either a failed extraction alone or an extraction
    # followed by an actual answer invocation. Successful extraction followed by
    # pre-dispatch failure is recorded in attempts.extraction_ref, without a fake
    # VQA invocation or an invalid extraction-only-success VQA trace.
    trace_extraction = extraction if (extraction is not None and
        (attempt.invocation is not None or extraction.terminal_outcome is not c.BranchOutcome.OK)) else None
    refs = tuple(stage.ref for stage in (trace_extraction, attempt.invocation) if stage is not None)
    ok = attempt.result is not None and attempt.result.status is c.BranchOutcome.OK
    reason = c.MISSING if ok else attempt.reason
    require(ok or reason is not None, "failed trace missing actual reason")
    blocked = reason is c.ErrorCode.POLICY_BLOCKED
    trace = e.VqaOutputTrace(eval_ref=journal.ref, image_id=image_id, question_id=question_id,
        response_id=e.new_response_id(), raw_model_output=None if blocked else attempt.raw,
        validated_model_output=attempt.result if ok else None,
        controller_generated_response=None, policy_blocked=blocked, retrieval_status=attempt.retrieval_status,
        invocation_refs=refs, reason_code=reason)
    journal.append_trace(trace)
    return trace


def skipped_attempt(journal, image_id, question_id, operation, error, *, stage, entry=None, extraction=None):
    bound = entry.bound if entry is not None else None
    evidence = entry.evidence if entry is not None else None
    status = c.RetrievalStatus.NOT_APPLICABLE if bound is None else bound.request.context_provenance.retrieval_status
    row = {"image_id": image_id, "question_id": question_id, "operation": operation.value, "stage": stage,
           "model_invoked": False, "invocation_id": None, "outcome": None, "reason_code": error.value,
           "parse_status": "not_attempted", "schema_validation_status": "not_attempted", "retrieval_status": status.value,
           "bind_ms": entry.bind_ms if entry else None, "preflight_ms": entry.preflight_ms if entry else None,
           "total_latency_ms": None, "generation_ms": None, "input_tokens": evidence.input_tokens if evidence else None,
           "kb_tokens": evidence.kb_tokens if evidence else None, "output_tokens": None,
           "shared_inputs_sha256": evidence.shared_inputs_sha256 if evidence else None,
           "peak_vram_allocated_mib": None, "peak_vram_reserved_mib": None,
           "rss_mib": None, "peak_working_set_mib": None, "attribute_count": None,
           "extraction_ref": obj(extraction.ref) if extraction is not None else None,
           "timestamp": utc()}
    journal.append_attempt(row)
    return Attempt(None, None, None, None, error, status, row)


def execute(backend, profile, journal, entry, image_id, question_id, operation, *, extraction=None, torch=None, process=None):
    if entry.error is not None:
        return skipped_attempt(journal, image_id, question_id, operation, entry.error, stage="pre_dispatch", entry=entry, extraction=extraction)
    bound = entry.bound
    require(bound is not None and entry.evidence is not None, "prepared call missing bound native evidence")
    if torch is not None:
        torch.cuda.reset_peak_memory_stats(0)
    execution = AssistantAdapter(backend, trusted_profile=profile, scope=bound.scope).execute_with_capture(
        bound.request, profile=profile, expected_input=entry.evidence,
    )
    result = execution.result
    ok = result.status is c.BranchOutcome.OK
    code = None if ok else result.error.code
    evidence = execution.input_evidence
    memory = process.memory_info() if process is not None else None
    invocation = None
    contents = result.generated if ok else None
    # An extraction can publish the exact schema-validated array, even if the
    # model returned fewer than eight observations. Completeness is a separate
    # measured quality criterion; missing values are never manufactured.
    snapshot = serialize_attributes(contents.attributes) if ok and operation is c.Operation.ATTRIBUTES else None
    if execution.model_invoked:
        require(evidence is not None, "dispatched call missing actual native input evidence")
        consumed = (e.AttributeInputRef(producer=extraction.ref,
                    attributes_sha256=extraction.produced_attributes_sha256) if extraction is not None else None)
        invocation = e.E14ModelInvocation(eval_ref=journal.ref, invocation_id=str(uuid4()), stage_type=operation,
            image_id=image_id, question_id=question_id, model=profile.model, profile_id=profile.profile_id,
            raw_output=execution.raw_output, parse_status=execution.parse_status, schema_validation_status=execution.schema_validation_status,
            terminal_outcome=result.status, error_code=code, latency_ms=result.latency_ms,
            context_provenance=bound.request.context_provenance,
            validated_stage_output=(contents.attributes if operation is c.Operation.ATTRIBUTES else contents) if ok else None,
            produced_attributes_sha256=digest(snapshot) if snapshot is not None else None, consumed_attributes=consumed)
        capture = e.InvocationCapture(request=bound.request, profile=profile, policy_mode=bound.scope.policy_mode,
            raw_output=execution.raw_output, terminal_outcome=result.status, error_code=code, mapping=bound.scope.mapping,
            retrieval=bound.scope.retrieval, published_attributes=snapshot, shared_inputs_sha256=evidence.shared_inputs_sha256)
        journal.append_invocation(invocation, capture, {"invocation_id": invocation.invocation_id,
            "image_digest": bound.request.image_digest, "question": bound.request.question, "operation": operation.value,
            "policy_mode": bound.request.policy_mode.value, "cnn_context": None,
            "context_provenance": obj(bound.request.context_provenance), "kb_context": bound.request.kb_context,
            "allowed_source_ids": list(bound.request.allowed_source_ids),
            "generation_constraint_sha256": schema_sha256(operation, bound.request.allowed_source_ids),
            "retrieval_result": None if bound.retrieval is None else obj(bound.retrieval.result),
            "shared_inputs_sha256": evidence.shared_inputs_sha256, "input_tokens": evidence.input_tokens,
            "kb_tokens": evidence.kb_tokens, "produced_snapshot_utf8": None if snapshot is None else snapshot.decode("utf-8"),
            "consumed_attributes": None if consumed is None else obj(consumed)})
    row = {"image_id": image_id, "question_id": question_id, "operation": operation.value, "stage": "executed" if execution.model_invoked else "pre_dispatch",
           "model_invoked": execution.model_invoked, "invocation_id": invocation.invocation_id if invocation else None,
           "outcome": result.status.value, "reason_code": None if code is None else code.value,
           "parse_status": execution.parse_status.value, "schema_validation_status": execution.schema_validation_status.value,
           "retrieval_status": bound.request.context_provenance.retrieval_status.value,
           "bind_ms": entry.bind_ms, "preflight_ms": entry.preflight_ms, "adapter_latency_ms": result.latency_ms,
           "total_latency_ms": entry.bind_ms + result.latency_ms, "generation_ms": execution.generation_ms,
           "input_tokens": evidence.input_tokens if evidence else None, "kb_tokens": evidence.kb_tokens if evidence else None,
           "output_tokens": execution.output_tokens, "shared_inputs_sha256": evidence.shared_inputs_sha256 if evidence else None,
           "peak_vram_allocated_mib": None if torch is None else torch.cuda.max_memory_allocated(0) / 2**20,
           "peak_vram_reserved_mib": None if torch is None else torch.cuda.max_memory_reserved(0) / 2**20,
           "rss_mib": None if memory is None else memory.rss / 2**20,
           "peak_working_set_mib": None if memory is None else getattr(memory, "peak_wset", memory.rss) / 2**20,
           "attribute_count": len(contents.attributes) if contents is not None else None,
           "extraction_ref": None if extraction is None else obj(extraction.ref), "timestamp": utc()}
    journal.append_attempt(row)
    return Attempt(result.status, result, execution.raw_output, invocation, code, bound.request.context_provenance.retrieval_status, row)


def open_journal(folder, pipeline, variant, provenance, config_name, config_bytes):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / config_name).write_bytes(config_bytes)
    append_record(folder / "run_events.ndjson", provenance)
    atomic_json(folder / "run_provenance.json", obj(provenance))
    for name in ("attempts.ndjson", "vqa_traces.ndjson", "invocations.ndjson", "capture_metadata.ndjson"):
        (folder / name).touch(exist_ok=False)
    return Journal(pipeline, variant, folder, provenance)


def make_journals(run_root, config_bytes, config, profile, artifact_bytes, corpus, started, environment_ref, git_sha,
                  pipelines, execution_mode):
    journals = {}
    for pipeline in pipelines:
        pair_id = run_root.name + ":" + pipeline
        for variant in VARIANTS:
            ref = new_ref(variant)
            folder = run_root / ref.experiment_id / ref.run_id
            run_config = json_bytes({"base_config_sha256": digest(config_bytes), "pipeline": pipeline, "variant": variant,
                                      "phase": "pilot", "paired_group_id": pair_id, "execution_mode": execution_mode,
                                      "manifest_sha256": corpus.manifest.manifest_sha256,
                                      "execution_questions_sha256": corpus.manifest.questions_sha256})
            kwargs = {"kb_sha256": config["kb_sha256"]} if variant == "B" else {}
            provenance = e.RunProvenance(eval_ref=ref, phase=e.RunPhase.PILOT, execution_status=e.RunExecutionStatus.RUNNING,
                git_sha=git_sha, protocol_revision="task08-research-protocol@" + git_sha, lock_ref=None,
                config_sha256=digest(run_config), environment_ref=environment_ref, mapping_sha256=config["mapping_sha256"],
                manifest_sha256=corpus.manifest.manifest_sha256,
                profiles=(e.RunProfileRef(profile_id=profile.profile_id, model=profile.model),),
                artifact_hashes={name: digest(raw) for name, raw in artifact_bytes.items()},
                started_at=started, finished_at=None, paired_group_id=pair_id, **kwargs)
            e.verify_run_artifacts(provenance, artifact_bytes)
            journals[pipeline, variant] = open_journal(folder, pipeline, variant, provenance, "run_config.json", run_config)
    return journals


def available_input_digest(pipeline, slot):
    # This is NOT a processed-input hash. A missing slot has no answer invocation,
    # but the shared validator requires a key for every planned slot. A namespaced
    # placeholder cannot match an actual captured input and is recorded as absent.
    return digest(("NO_PROCESSED_INPUT\0" + pipeline + "\0" + "\0".join(slot)).encode("utf-8"))


def validate_pair(pipeline, journals, cohort, release, profile, inputs):
    ja, jb = (journals[pipeline, v] for v in VARIANTS)
    runs = (ja.provenance, jb.provenance)
    scope = cohort.manifest
    trusted = {j.ref: e.TrustedRun(provenance=j.provenance, manifest=scope, approved_lock_ref=None,
                                    knowledge=release.knowledge if j.variant == "B" else None) for j in (ja, jb)}
    refs = {**ja.captures, **jb.captures}
    observed = {slot: inputs.get(slot) or available_input_digest(pipeline, slot) for slot in scope.questions}
    pair = e.E14PairLock(paired_group_id=ja.provenance.paired_group_id, a=ja.ref, b=jb.ref,
        answer_stage=c.Operation.ATTRIBUTES_AND_VQA if pipeline == "single_pass" else c.Operation.VQA,
        shared_extraction=pipeline == "multi_pass", shared_inputs=observed)
    e.validate_e14_evidence((*ja.traces, *jb.traces), (*ja.invocations, *jb.invocations),
        runs=runs, trusted_runs=trusted, captures=refs, serialize_attributes=serialize_attributes, pair=pair)


def validate_reduced_plan(plan, config, config_bytes, profile, full_corpus, decision):
    require(plan["phase"] == "pilot" and plan["formal_enabled"] is False and plan["revision"] == "pilot16-reduced-local-plan-v1"
            and plan["comparison_group"] == decision["comparison_group"]
            and plan["base_config_sha256"] == digest(config_bytes)
            and plan["profile_config_sha256"] == profile.config_sha256
            and plan["original_pending_manifest_sha256"] == full_corpus.original_manifest_sha256,
            "reduced pilot plan does not bind the exact local comparison/profile", c.ErrorCode.POLICY_BLOCKED)
    comparison_ids = set(plan["comparison_image_ids"])
    continuation = tuple(plan["continuation_image_ids"])
    require(comparison_ids == set(config["staged_comparison"]["image_ids"]) == set(decision["comparison_image_ids"])
            and len(comparison_ids) == 8 and len(continuation) == len(set(continuation)) == 8
            and not comparison_ids & set(continuation), "reduced pilot subruns overlap or have wrong counts")
    full_ids = comparison_ids | set(continuation)
    require(full_ids <= set(full_corpus.manifest.images) and len(full_ids) == plan["expected_total_images"] == 16
            and plan["expected_total_questions"] == 48 and plan["expected_continuation_images"] == 8
            and plan["expected_continuation_questions"] == 24 and plan["questions_per_image"] == 3
            and Counter(i[4] for i in full_ids) == {"I":10,"O":3,"N":3}, "reduced pilot must be the exact 10/3/3 candidate subset")
    def group(image_id):
        return int(image_id[5:]) // 3 + 1
    canonical = {f"G{group(i)}": i for i in full_ids if i[4] == "I"}
    require(len(canonical) == 10 and canonical == plan["canonical_group_ids"], "reduced pilot must cover each canonical morphology group once")
    # Match the prepared deterministic source order and group selection, rather
    # than allowing the experiment's outputs to select new favorable samples.
    order = sorted(full_corpus.manifest.images)
    random.Random(config["order_seed"]).shuffle(order)
    missing = set(range(1, 11)) - {group(i) for i in comparison_ids if i[4] == "I"}
    expected = set()
    external = {"O":1,"N":1}
    for i in order:
        if i in comparison_ids:
            continue
        if i[4] == "I" and group(i) in missing:
            expected.add(i)
            missing.remove(group(i))
        elif i[4] in external and external[i[4]] > 0:
            expected.add(i)
            external[i[4]] -= 1
    require(not missing and not any(external.values()) and expected == set(continuation), "reduced plan selection differs from seeded rule")
    return continuation


def validate_pilot30_plan(plan, config, config_bytes, profile, full_corpus, decision, pilot16_root):
    require(plan["phase"] == "pilot" and plan["formal_enabled"] is False
            and plan["revision"] == "pilot30-local-extension-v1"
            and plan["comparison_group"] == decision["comparison_group"]
            and plan["pilot16_continuation_group"] == pilot16_root.name
            and plan["base_config_sha256"] == digest(config_bytes)
            and plan["profile_config_sha256"] == profile.config_sha256
            and plan["original_pending_manifest_sha256"] == full_corpus.original_manifest_sha256
            and decision["selected_pipeline"] == "single_pass",
            "Pilot-30 requires the exact Pilot-16 comparison and Single-pass profile", c.ErrorCode.POLICY_BLOCKED)
    sealed = {}
    for filename, key in (("pilot16_plan.json", "pilot16_plan_sha256"), ("run_map.json", "pilot16_run_map_sha256"),
                          ("final_status.json", "pilot16_completion_sha256"),
                          ("pilot16_aggregate/pilot16_metrics.json", "pilot16_metrics_sha256")):
        raw = (pilot16_root / filename).read_bytes()
        c.verify_sha256(raw, plan[key])
        sealed[filename] = c.decode_json(raw)
    prior_map = sealed["run_map.json"]
    prior_final = sealed["final_status.json"]
    require(prior_map["phase"] == "pilot" and prior_map["formal_enabled"] is False
            and prior_map["execution_mode"] == "selected-continuation"
            and prior_map["selected_pipeline"] == "single_pass"
            and prior_map["pilot16_plan_sha256"] == plan["pilot16_plan_sha256"]
            and prior_map["base_config_sha256"] == plan["base_config_sha256"]
            and prior_map["profile_config_sha256"] == plan["profile_config_sha256"]
            and prior_final["state"] == "COMPLETED"
            and prior_final["paired_contract_validation"]["single_pass"]["status"] == "PASS",
            "Pilot-16 continuation evidence is incomplete or incompatible")
    previous = sealed["pilot16_plan.json"]
    used_ids = set(previous["comparison_image_ids"]) | set(validate_reduced_plan(
        previous, config, config_bytes, profile, full_corpus, decision,
    ))
    metrics = sealed["pilot16_aggregate/pilot16_metrics.json"]
    require(metrics["image_count"] == len(used_ids) == 16 and metrics["question_count"] == 48
            and metrics["question_traces"] == 96 and metrics["selected_pipeline"] == "single_pass"
            and metrics["subrun_groups"] == {"comparison": decision["comparison_group"], "continuation": pilot16_root.name},
            "expected completed Pilot-16 aggregate")

    order = sorted(full_corpus.manifest.images)
    random.Random(config["order_seed"]).shuffle(order)
    remaining_groups = set(range(1, 11))
    remaining_external = {"O": 2, "N": 2}
    expected = []
    for image_id in order:
        if image_id in used_ids:
            continue
        kind = image_id[4]
        if kind == "I":
            group = int(image_id[5:]) // 3 + 1
            if group in remaining_groups:
                expected.append(image_id)
                remaining_groups.remove(group)
        elif kind in remaining_external and remaining_external[kind] > 0:
            expected.append(image_id)
            remaining_external[kind] -= 1
    chosen = tuple(plan["extension_image_ids"])
    require(not remaining_groups and not any(remaining_external.values())
            and chosen == tuple(expected) and len(chosen) == plan["expected_extension_images"] == 14
            and plan["expected_extension_questions"] == 42 and plan["expected_total_images"] == 30
            and plan["expected_total_questions"] == 90
            and Counter(i[4] for i in used_ids | set(chosen)) == {"I": 20, "O": 5, "N": 5},
            "Pilot-30 plan differs from the frozen disjoint 20/5/5 selection")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-e14-configs", action="store_true", help="check the draft E14-A/B pair without loading data or models")
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-root", type=Path, help="private output store outside repository and input directory")
    parser.add_argument("--mode", choices=("comparison", "selected-full", "selected-continuation", "pilot30-extension", "full-both"), default="full-both")
    parser.add_argument("--selection-file", type=Path, help="completed fixed-subset technical decision, required for selected-full")
    parser.add_argument("--reduced-plan", type=Path, help="pinned Pilot-16 disjoint continuation plan")
    parser.add_argument("--pilot16-root", type=Path, help="completed Pilot-16 continuation used for Pilot-30")
    parser.add_argument("--expansion-plan", type=Path, help="pinned Pilot-30 extension plan")
    parser.add_argument("--confirm-local-pilot-scope", action="store_true", help="caller confirms scope/audit is complete for the exact local candidate; not formal approval")
    parser.add_argument("--check-only", action="store_true", help="validate candidate companion records and pins only; no image decode/model")
    args = parser.parse_args()
    if args.check_e14_configs:
        from scripts.evaluate_vlm_assistant_formal import check_draft_configs

        check_draft_configs()
        print("PASS: matched E14-A/B draft configs. Formal execution requires approved H3 and a staged Protocol Lock.")
        return 0
    if args.pilot_root is None or args.model_dir is None or args.output_root is None:
        parser.error("pilot mode requires --pilot-root, --model-dir and --output-root")
    config_bytes, config, profile, limits = load_config()
    cohort = load_local_pilot_corpus(args.pilot_root, pins=config["input_pins"], revision=config["revision"],
        image_count=config["image_count"], questions_per_image=config["questions_per_image"], scope_ref=PILOT_SCOPE,
        confirmed_local_dev_scope=args.confirm_local_pilot_scope)
    release = load_assistant_knowledge(ROOT, expected_manifest_sha256=config["kb_manifest_sha256"])
    require(release.knowledge.kb_sha256 == config["kb_sha256"] and release.mapping.mapping_sha256 == config["mapping_sha256"],
            "pilot KB/mapping pin mismatch", c.ErrorCode.HASH_MISMATCH)
    require(len(cohort.manifest.questions) == config["design"]["expected_question_slots_per_pipeline_condition"], "wrong pilot question count")
    pipelines = PIPELINES
    selected = None
    selection_bytes = None
    reduced_plan_bytes = None
    expansion_plan_bytes = None
    comparison = config["staged_comparison"]
    if args.mode == "comparison":
        ids = tuple(comparison["image_ids"])
        require(len(ids) == comparison["expected_images"] == 8 and Counter(i[4] for i in ids) == {"I":4,"O":2,"N":2},
                "comparison selection must be 4/2/2 fixed IDs")
        cohort = restrict_local_pilot_corpus(cohort, ids, scope_ref=PILOT_SCOPE + ":comparison8")
        require(len(cohort.manifest.questions) == comparison["expected_questions"] == 24, "comparison companion count mismatch")
    elif args.mode in ("selected-full", "selected-continuation", "pilot30-extension"):
        require(args.selection_file is not None, "selected mode requires a completed comparison decision", c.ErrorCode.POLICY_BLOCKED)
        selection_path = args.selection_file.resolve(strict=True)
        require(selection_path.name == "technical_selection.json" and selection_path.parent.is_relative_to(args.output_root.resolve()),
                "selection must come from a local comparison run", c.ErrorCode.POLICY_BLOCKED)
        selection_bytes = selection_path.read_bytes()
        decision = c.decode_json(selection_bytes)
        comparison_map = c.decode_json((selection_path.parent / "run_map.json").read_bytes())
        comparison_final = c.decode_json((selection_path.parent / "final_status.json").read_bytes())
        require(decision["state"] == "TECHNICAL_SELECTION_READY" and comparison_map["execution_mode"] == "comparison"
                and comparison_final["state"] == "COMPLETED" and all(x["status"] == "PASS" for x in comparison_final["paired_contract_validation"].values())
                and decision["profile_config_sha256"] == profile.config_sha256 and decision["base_config_sha256"] == digest(config_bytes)
                and decision["original_pending_manifest_sha256"] == cohort.original_manifest_sha256
                and set(decision["comparison_image_ids"]) == set(comparison["image_ids"])
                and decision["comparison_group"] == selection_path.parent.name
                and decision["technical_metrics_sha256"] == digest((selection_path.parent / "comparison_technical_metrics.json").read_bytes()),
                "local comparison decision or pinned evidence mismatch", c.ErrorCode.POLICY_BLOCKED)
        selected = decision["selected_pipeline"]
        require(selected in PIPELINES, "no feasible selected pipeline", c.ErrorCode.POLICY_BLOCKED)
        pipelines = (selected,)
        if args.mode == "selected-continuation":
            require(args.reduced_plan is not None, "Pilot-16 continuation requires an explicit reduced plan", c.ErrorCode.POLICY_BLOCKED)
            reduced_plan_bytes = args.reduced_plan.resolve(strict=True).read_bytes()
            ids = validate_reduced_plan(c.decode_json(reduced_plan_bytes), config, config_bytes, profile, cohort, decision)
            cohort = restrict_local_pilot_corpus(cohort, ids, scope_ref=PILOT_SCOPE + ":pilot16-continuation")
            require(len(cohort.manifest.images) == 8 and len(cohort.manifest.questions) == 24, "reduced continuation cohort mismatch")
        elif args.mode == "pilot30-extension":
            require(args.expansion_plan is not None and args.pilot16_root is not None,
                    "Pilot-30 requires the frozen extension plan and completed Pilot-16")
            prior_root = args.pilot16_root.resolve(strict=True)
            require(prior_root.is_relative_to(args.output_root.resolve()),
                    "Pilot-16 baseline must be in the approved private run store", c.ErrorCode.POLICY_BLOCKED)
            expansion_plan_bytes = args.expansion_plan.resolve(strict=True).read_bytes()
            ids = validate_pilot30_plan(c.decode_json(expansion_plan_bytes), config, config_bytes, profile, cohort,
                                        decision, prior_root)
            cohort = restrict_local_pilot_corpus(cohort, ids, scope_ref=PILOT_SCOPE + ":pilot30-extension")
            require(len(cohort.manifest.images) == 14 and len(cohort.manifest.questions) == 42, "Pilot-30 extension count mismatch")
    else:
        require(args.selection_file is None, "selection_file is only used for selected-full")
    image_count = len(cohort.manifest.images)
    question_count = len(cohort.manifest.questions)
    planned_traces = question_count * 2 * len(pipelines)
    planned_max_calls = planned_traces + (image_count if "multi_pass" in pipelines else 0)
    if args.check_only:
        print(f"PASS: exact development pins, {image_count} images, {question_count} companion slots, mode {args.mode}; no inference", flush=True)
        return 0
    # No output path inside the input store, source repository, or scorer store.
    output_root = args.output_root.resolve()
    require(not output_root.is_relative_to(ROOT) and not output_root.is_relative_to(cohort.root)
            and not cohort.root.is_relative_to(output_root), "output must be a separate private run store", c.ErrorCode.POLICY_BLOCKED)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import psutil
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 unavailable", c.ErrorCode.MODEL_UNAVAILABLE)
    gpu = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    require(free >= 5500 * 2**20, "insufficient GPU VRAM before pilot; release local demo worker", c.ErrorCode.RESOURCE_EXHAUSTED)
    env = {"python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
           "system_ram_mib": psutil.virtual_memory().total / 2**20, "gpu": gpu.name, "gpu_total_mib": total / 2**20,
           "gpu_free_mib_before_load": free / 2**20, "cuda": torch.version.cuda, "native_versions": dict(NATIVE_VERSIONS),
           "torch_threads": torch.get_num_threads(), "pid": os.getpid(), "device": profile.device, "dtype": profile.dtype}
    try:
        env["driver_version"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                check=True, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        env["driver_version"] = None
    output_root.mkdir(parents=True, exist_ok=True)
    run_root = output_root / ("pilot40_" + args.mode + "_" + stamp() + "_" + uuid4().hex[:8])
    run_root.mkdir(exist_ok=False)
    print("RUN_ROOT", str(run_root), flush=True)
    environment_bytes = json_bytes(env)
    (run_root / "environment.json").write_bytes(environment_bytes)
    (run_root / "pilot_images_local_scope.ndjson").write_bytes(cohort.local_execution_manifest_bytes)
    qraw = execution_questions_bytes(cohort)
    (run_root / "execution_questions.ndjson").write_bytes(qraw)
    (run_root / "base_config.json").write_bytes(config_bytes)
    artifacts = {**cohort.input_bytes, "pilot_images_local_scope.ndjson": cohort.local_execution_manifest_bytes,
                 "execution_questions.ndjson": qraw, "base_config.json": config_bytes, "environment.json": environment_bytes}
    if selection_bytes is not None:
        (run_root / "comparison_selection.json").write_bytes(selection_bytes)
        artifacts["comparison_selection.json"] = selection_bytes
    if reduced_plan_bytes is not None:
        (run_root / "pilot16_plan.json").write_bytes(reduced_plan_bytes)
        artifacts["pilot16_plan.json"] = reduced_plan_bytes
    if expansion_plan_bytes is not None:
        (run_root / "pilot30_plan.json").write_bytes(expansion_plan_bytes)
        artifacts["pilot30_plan.json"] = expansion_plan_bytes
    for rel in ("src/vlm/contracts.py", "src/vlm/evidence.py", "src/vlm/assistant.py", "src/vlm/assistant_knowledge.py",
                "src/vlm/qwen_backend.py", "src/vlm/structured_output.py", "src/vlm/retrieval.py", "src/vlm/knowledge_base.py", "src/vlm/pilot_assistant.py",
                "requirements-vlm-assistant.txt",
                "scripts/evaluate_vlm_assistant.py", "docs/research/vlm/research_protocol.md"):
        artifacts[rel] = (ROOT / rel).read_bytes()
    (run_root / "artifact_pins.json").write_bytes(json_bytes({key: digest(value) for key, value in artifacts.items()}))
    base_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    start_utc = utc()
    journals = make_journals(run_root, config_bytes, config, profile, artifacts, cohort, start_utc,
                             "local-pilot-env-sha256:" + digest(environment_bytes), base_sha, pipelines, args.mode)
    run_map = [{"pipeline": j.pipeline, "variant": j.variant, "experiment_id": j.ref.experiment_id, "run_id": j.ref.run_id,
                "directory": j.root.relative_to(run_root).as_posix()} for j in journals.values()]
    (run_root / "run_map.json").write_bytes(json_bytes({"phase": "pilot", "scope": cohort.manifest.scope.scope_ref,
        "scope_note": "local development execution requested/confirmed by operator; no independent formal approval or H3 claimed",
        "original_pending_manifest_sha256": cohort.original_manifest_sha256, "local_execution_manifest_sha256": cohort.manifest.manifest_sha256,
        "execution_questions_sha256": cohort.manifest.questions_sha256, "base_config_sha256": digest(config_bytes),
        "profile_config_sha256": profile.config_sha256, "execution_mode": args.mode, "pipelines": list(pipelines),
        "image_count": image_count, "question_count": question_count, "planned_question_traces": planned_traces,
        "selected_pipeline": selected, "comparison_selection_sha256": None if selection_bytes is None else digest(selection_bytes),
        "pilot16_plan_sha256": None if reduced_plan_bytes is None else digest(reduced_plan_bytes),
        "pilot30_plan_sha256": None if expansion_plan_bytes is None else digest(expansion_plan_bytes),
        "runs": run_map, "formal_enabled": False, "scorer_records_loaded": False}))
    backend = QwenLocalBackend(args.model_dir, trusted_profile=profile)
    client = AssistantKnowledgeClient(release, trusted_profile=profile, tokenizer=backend)
    image_ids = sorted(cohort.manifest.images)
    random.Random(config["order_seed"]).shuffle(image_ids)
    (run_root / "schedule.json").write_bytes(json_bytes({"image_ids": image_ids, "order_seed": config["order_seed"],
        "pipeline_order": "single,multi on even image index; multi,single on odd", "AB_order": "alternate by image/question/pipeline index"}))
    pairs = {name: {} for name in pipelines}
    pair_log = run_root / "paired_inputs.ndjson"
    pair_log.touch(exist_ok=False)
    start = perf_counter()
    run_error = None
    verified_pairs = 0

    def progress(state, current=None):
        attempts = sum(len(j.attempts) for j in journals.values())
        traced = sum(len(j.traces) for j in journals.values())
        invocations = sum(len(j.invocations) for j in journals.values())
        elapsed = perf_counter() - start
        summary = {"state": state, "current": current, "started_at": start_utc, "updated_at": utc(),
            "elapsed_seconds": elapsed, "planned_question_traces": planned_traces, "question_traces": traced,
            "planned_max_invocations": planned_max_calls, "model_invocations": invocations, "attempts": attempts,
            "verified_preflight_pairs": verified_pairs,
            "eta_seconds_rough": (elapsed / traced * (planned_traces - traced)) if traced else None,
            "per_run": {p + "_" + v: {"traces": len(j.traces), "invocations": len(j.invocations),
                                       "valid_vqa_results": sum(t.validated_model_output is not None for t in j.traces)}
                        for (p, v), j in journals.items()}}
        atomic_json(run_root / "progress.json", summary)
        return summary

    status = e.RunExecutionStatus.ABORTED
    try:
        progress("WARMUP")
        # Cold synthetic invocation never enters any pilot directory/funnel.
        warm_ref = new_ref("A", "exploratory")
        pixels = bytes((255, 0, 0)) * (256 * 256)
        synthetic = c.ValidatedRgb(width=256, height=256, pixels=pixels, image_digest=digest(b"pilot-warmup-red\0" + pixels))
        cold = perf_counter()
        warm_bound = client.bind(image=synthetic, operation=c.Operation.ATTRIBUTES_AND_VQA, question="Ảnh có màu chủ đạo gì?",
                                  policy_mode=c.PolicyMode.OBSERVATION_ONLY, intent=LookupIntent(LookupKind.NOT_NEEDED),
                                  use_kb=False, cnn_context=None, eval_ref=warm_ref, offline=True)
        torch.cuda.reset_peak_memory_stats(0)
        warm = AssistantAdapter(backend, trusted_profile=profile, scope=warm_bound.scope).execute_with_capture(warm_bound.request, profile=profile)
        warm_info = {"synthetic_only": True, "status": warm.result.status.value, "model_invoked": warm.model_invoked,
                     "wall_ms": (perf_counter() - cold) * 1000, "generation_ms": warm.generation_ms,
                     "adapter_latency_ms": warm.result.latency_ms, "parse_status": warm.parse_status.value,
                     "schema_status": warm.schema_validation_status.value, "raw_output": warm.raw_output,
                     "peak_vram_allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
                     "peak_vram_reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20,
                     "error_code": None if warm.result.status is c.BranchOutcome.OK else warm.result.error.code.value}
        atomic_json(run_root / "synthetic_cold_warmup.json", warm_info)
        require(warm.model_invoked and (warm.result.status is c.BranchOutcome.OK or warm.result.error.code is c.ErrorCode.INVALID_OUTPUT),
                "synthetic warmup failed; real pilot not started", c.ErrorCode.MODEL_UNAVAILABLE)
        print("WARMUP", warm_info["status"], round(warm_info["wall_ms"] / 1000, 2), "seconds", flush=True)
        process = psutil.Process()
        for image_index, image_id in enumerate(image_ids):
            rgb = cohort.load_rgb(image_id, max_pixels=limits.max_image_pixels)
            slots = sorted(slot for slot in cohort.manifest.questions if slot[0] == image_id)
            pipeline_order = pipelines if image_index % 2 == 0 else pipelines[::-1]
            for pipeline in pipeline_order:
                ja = journals[pipeline, "A"]
                extraction = None
                attributes = None
                operation = c.Operation.ATTRIBUTES_AND_VQA if pipeline == "single_pass" else c.Operation.VQA
                if pipeline == "multi_pass":
                    projection = e.project_runtime_input(cohort.manifest, image_id=image_id, image=rgb, operation=c.Operation.ATTRIBUTES)
                    entry = prep(client.bind, backend, profile, limits, ja.ref, projection, c.PolicyMode.OBSERVATION_ONLY,
                                 LookupIntent(LookupKind.NOT_NEEDED), None)
                    ex = execute(backend, profile, ja, entry, image_id, None, c.Operation.ATTRIBUTES,
                                 torch=torch, process=process)
                    extraction = ex.invocation
                    if ex.result is None or ex.result.status is not c.BranchOutcome.OK:
                        for _, qid in slots:
                            for variant in VARIANTS:
                                journal = journals[pipeline, variant]
                                skipped = skipped_attempt(journal, image_id, qid, operation, ex.reason, stage="blocked_by_extraction", extraction=extraction)
                                make_trace(journal, image_id, qid, skipped, extraction=extraction)
                        progress("RUNNING", f"{image_id}/{pipeline}/extraction failed")
                        if ex.reason in SERIOUS:
                            raise c.ContractError("shared extraction encountered serious failure", ex.reason)
                        continue
                    require(extraction is not None and extraction.produced_attributes_sha256 is not None,
                            "valid extraction did not publish a captured snapshot")
                    attributes = ex.result.generated.attributes
                for q_index, (_, qid) in enumerate(slots):
                    slot = (image_id, qid)
                    question_plan = cohort.intents[slot]
                    projection = e.project_runtime_input(cohort.manifest, image_id=image_id, image=rgb, operation=operation, question_id=qid)
                    scheduled = {v: prep(client.bind, backend, profile, limits, journals[pipeline, v].ref, projection,
                                         question_plan.policy, question_plan.intent, attributes) for v in VARIANTS}
                    evs = {v: item.evidence for v, item in scheduled.items() if item.evidence is not None}
                    hashes = {val.shared_inputs_sha256 for val in evs.values()}
                    matched = len(evs) == 2 and len(hashes) == 1
                    append_json(pair_log, {"pipeline": pipeline, "image_id": image_id, "question_id": qid,
                        "image_digest": rgb.image_digest, "policy_mode": question_plan.policy.value,
                        "shared_extraction_ref": None if extraction is None else obj(extraction.ref),
                        "shared_attributes_sha256": None if extraction is None else extraction.produced_attributes_sha256,
                        "verified_pair": matched, "A": None if "A" not in evs else {"hash": evs["A"].shared_inputs_sha256,
                            "input_tokens": evs["A"].input_tokens, "kb_tokens": evs["A"].kb_tokens},
                        "B": None if "B" not in evs else {"hash": evs["B"].shared_inputs_sha256,
                            "input_tokens": evs["B"].input_tokens, "kb_tokens": evs["B"].kb_tokens},
                        "A_error": None if scheduled["A"].error is None else scheduled["A"].error.value,
                        "B_error": None if scheduled["B"].error is None else scheduled["B"].error.value})
                    require(len(hashes) <= 1, "A/B actual preprocessed common inputs differ before dispatch", c.ErrorCode.TOKEN_TRUNCATION)
                    if hashes:
                        pairs[pipeline][slot] = next(iter(hashes))
                    if matched:
                        verified_pairs += 1
                    require("A" not in evs or evs["A"].kb_tokens == 0, "A carries KB input", c.ErrorCode.POLICY_BLOCKED)
                    ab_order = VARIANTS if (image_index + q_index + PIPELINES.index(pipeline)) % 2 == 0 else VARIANTS[::-1]
                    for variant in ab_order:
                        journal = journals[pipeline, variant]
                        progress("RUNNING", f"{image_id}/{qid}/{pipeline}/{variant}")
                        attempt = execute(backend, profile, journal, scheduled[variant], image_id, qid, operation,
                                          extraction=extraction, torch=torch, process=process)
                        make_trace(journal, image_id, qid, attempt, extraction=extraction)
                        if attempt.reason in SERIOUS:
                            raise c.ContractError("pilot stopped on resource/integrity error", attempt.reason)
                    progress("RUNNING", f"{image_id}/{qid}/{pipeline}/paired done")
            info = progress("RUNNING", f"completed image {image_index + 1}/{image_count}")
            # Verify real stage/trace joins early, then periodically, so an
            # evidence producer error cannot waste a full device-long run.
            if image_index == 0 or (image_index + 1) % 8 == 0:
                for pipeline in pipelines:
                    validate_pair(pipeline, journals, cohort, release, profile, pairs[pipeline])
                append_json(run_root / "checkpoint_validations.ndjson", {
                    "completed_images": image_index + 1, "traces": info["question_traces"],
                    **{p: "PASS" for p in pipelines}, "checked_at": utc()})
            print(f"IMAGE {image_index+1}/{image_count} {image_id} | traces {info['question_traces']}/{planned_traces} | "
                  f"invocations {info['model_invocations']} | elapsed {info['elapsed_seconds']/60:.1f}m", flush=True)
            early = config["design"].get("early_engineering_schema_check")
            if early and args.mode == "full-both" and image_index + 1 == early["completed_images"]:
                minimum = early["minimum_valid_fraction_per_variant"]
                observed = {p + "_" + v: info["per_run"][p + "_" + v]["valid_vqa_results"] /
                            max(1, info["per_run"][p + "_" + v]["traces"]) for p in PIPELINES for v in VARIANTS}
                feasible = [p for p in PIPELINES if all(observed[p + "_" + v] >= minimum for v in VARIANTS)]
                atomic_json(run_root / "early_engineering_feasibility.json", {
                    "completed_images": image_index + 1, "threshold_proposal": minimum,
                    "valid_fractions": observed, "candidate_pipelines_meeting_check": feasible,
                    "note": "Development-only schema check; not formal deployment acceptance or VQA quality."})
                if not feasible:
                    run_error = {"reason": "Both candidate pipelines failed the predeclared early schema feasibility check; preserve records and review before a new revision.",
                                 "code": "ENGINEERING_FEASIBILITY_BLOCKED"}
                    break
            if (run_root / "STOP_AFTER_IMAGE.request").is_file():
                run_error = {"reason": "operator requested graceful stop after completed image checkpoint", "code": "OPERATOR_STOP"}
                break
        if run_error is None:
            require(all(len(j.traces) == len(cohort.manifest.questions) for j in journals.values()), "incomplete pilot cohort")
            status = e.RunExecutionStatus.COMPLETED
    except KeyboardInterrupt:
        run_error = {"reason": "operator interrupt", "code": "ABORTED"}
    except Exception as exc:
        run_error = {"reason": str(exc)[:400], "code": exc.code.value if isinstance(exc, c.ContractError) else type(exc).__name__}
        print("STOP", run_error, flush=True)
    finally:
        validation = {}
        finished = utc()
        for journal in journals.values():
            journal.provenance = replace(journal.provenance, execution_status=status, finished_at=finished)
        for pipeline in pipelines:
            try:
                validate_pair(pipeline, journals, cohort, release, profile, pairs[pipeline])
                validation[pipeline] = {"status": "PASS", "populated_shared_inputs": len(pairs[pipeline]),
                    "expected_question_slots": len(cohort.manifest.questions), "completed_cohort": status is e.RunExecutionStatus.COMPLETED}
            except Exception as exc:
                validation[pipeline] = {"status": "FAIL", "reason": str(exc)[:300]}
                status = e.RunExecutionStatus.FAILED
        if status is e.RunExecutionStatus.FAILED and run_error is None:
            run_error = {"reason": "Contract 06 paired evidence validation failed", "code": "INVALID_EVIDENCE"}
        for journal in journals.values():
            journal.provenance = replace(journal.provenance, execution_status=status)
            append_record(journal.root / "run_events.ndjson", journal.provenance)
            atomic_json(journal.root / "run_provenance.json", obj(journal.provenance))
        backend.close()
        atomic_json(run_root / "paired_contract_validation.json", validation)
        final = progress(status.value, "finished")
        final["error"] = run_error
        final["paired_contract_validation"] = validation
        atomic_json(run_root / "final_status.json", final)
        print("FINISHED", status.value, "traces", final["question_traces"], "invocations", final["model_invocations"], flush=True)
    return 0 if status is e.RunExecutionStatus.COMPLETED else 2


if __name__ == "__main__":
    raise SystemExit(main())
