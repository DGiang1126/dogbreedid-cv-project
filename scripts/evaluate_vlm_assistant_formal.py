"""E14 single-pass pair evaluator using the team's trusted Contract 06 inputs.

An authorized caller receives H3 and the staged Protocol Lock, validates the
manifest and constructs both TrustedRuns and the E14PairLock from those pins.
This evaluator owns evidence collection. The backend receives only bound model
requests derived from runtime projections.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
import random
from typing import Protocol

from src.vlm import contracts as c, evidence as e
from src.vlm.assistant import AssistantLimits, GenerationBackend
from src.vlm.assistant_knowledge import (
    AssistantKnowledge, AssistantKnowledgeClient, ContextTokenizer, LookupIntent, LookupKind,
    PUBLISHED_KB_V1_MANIFEST_SHA256, PUBLISHED_KB_V1_SHA256,
)
from src.vlm.qwen_backend import QWEN_MODEL, QWEN_REVISION, qwen_config_sha256

from scripts.evaluate_vlm_assistant import (
    ROOT, SERIOUS, VARIANTS, append_record, atomic_json, digest, execute, load_config, make_trace, obj, open_journal, prep,
    require, skipped_attempt, utc,
)
from scripts.summarize_vlm_pilot import distribution


CONFIGS = (
    ROOT / "configs/experiments/e14a_vlm_without_kb.yaml",
    ROOT / "configs/experiments/e14b_vlm_with_kb.yaml",
)
PENDING_FIELDS = frozenset({
    "lock_ref", "profile_approval_ref", "manifest_sha256", "questions_sha256", "annotations_sha256",
    "rubric_version", "policy_plan_sha256",
})
SHARED_FIELDS = PENDING_FIELDS | {
    "pipeline", "cnn_context", "order_seed", "profile_id", "profile_config_sha256", "model", "tokenizer_revision",
    "device", "dtype", "limits", "mapping_sha256",
}
ANSWER_STAGE = c.Operation.ATTRIBUTES_AND_VQA
PIPELINE = "single_pass"
REVIEW_INPUT_FILES = ("vqa_traces.ndjson", "invocations.ndjson")
REVIEW_HASHES_FILE = "review_input_hashes.json"
BENCHMARK_FILE = "benchmark_summary.json"
Slot = tuple[str, str]


@dataclass(frozen=True, slots=True)
class FormalRunInput:
    trusted: e.TrustedRun
    config: bytes
    artifacts: Mapping[str, bytes]


class E14Backend(GenerationBackend, ContextTokenizer, Protocol):
    """A generation backend with the matching tokenizer for retrieval."""


def _check_configs(config_a: bytes, config_b: bytes, *, status: str) -> tuple[dict, dict, AssistantLimits]:
    import yaml

    configs = []
    for variant, raw in zip(VARIANTS, (config_a, config_b), strict=True):
        try:
            config = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise c.ContractError("invalid E14 YAML configuration") from exc
        require(type(config) is dict and config.keys() == {"experiment_id", "phase", "status", "shared", "knowledge"},
                "unexpected E14 configuration fields")
        require(config["experiment_id"] == f"E14-{variant}" and config["phase"] == "formal"
                and config["status"] == status, f"E14-{variant} requires the {status} configuration",
                c.ErrorCode.POLICY_BLOCKED)
        configs.append(config)
    a, b = configs
    common, knowledge = a["shared"], b["knowledge"]
    require(type(common) is dict and common.keys() == SHARED_FIELDS and common == b["shared"],
            "A/B shared E14 configuration differs")
    require(common["pipeline"] == PIPELINE and common["cnn_context"] is None and type(common["order_seed"]) is int,
            "expected the Single-pass configuration with shared CNN context null")
    require(a["knowledge"] is None and type(knowledge) is dict and knowledge.keys() == {
        "release_manifest_sha256", "snapshot_sha256",
    }, "the KB slot is assigned to E14-B only")
    for expected_hash in (common["mapping_sha256"], *knowledge.values()):
        c.validate_sha256(expected_hash)
    try:
        limits = AssistantLimits(**common["limits"])
    except TypeError as exc:
        raise c.ContractError("invalid assistant limits in E14 configuration") from exc
    require(common["model"] == obj(QWEN_MODEL) and common["tokenizer_revision"] == QWEN_REVISION
            and common["device"] == "cuda:0" and common["dtype"] == "bfloat16"
            and common["profile_config_sha256"] == qwen_config_sha256(limits),
            "E14 profile differs from the pinned Qwen backend", c.ErrorCode.HASH_MISMATCH)
    return common, knowledge, limits


def check_draft_configs() -> None:
    common, knowledge, _ = _check_configs(*(path.read_bytes() for path in CONFIGS), status="draft")
    _, pilot, profile, _ = load_config()
    require(all(common[key] is None for key in PENDING_FIELDS), "draft configuration contains lock or cohort pins")
    require(common["profile_config_sha256"] == profile.config_sha256 and common["mapping_sha256"] == pilot["mapping_sha256"]
            and common["order_seed"] == pilot["order_seed"], "draft common inputs differ from the Pilot-16 proposal")
    require(knowledge == {"release_manifest_sha256": PUBLISHED_KB_V1_MANIFEST_SHA256,
                          "snapshot_sha256": PUBLISHED_KB_V1_SHA256}, "draft KB differs from published V1")


def _locked_policies(
    raw: bytes, expected_hash: str, slots: Mapping[Slot, e.Question],
) -> dict[Slot, tuple[c.PolicyMode | None, LookupIntent]]:
    c.verify_sha256(raw, expected_hash)
    rows = c.decode_json(raw)
    require(type(rows) is list, "locked question policy requires a JSON array")
    policies = {}
    for row in rows:
        require(type(row) is dict and row.keys() == {
            "image_id", "question_id", "policy_mode", "lookup_kind", "named_mentions",
        } and type(row["image_id"]) is str and type(row["question_id"]) is str
          and type(row["named_mentions"]) is list, "invalid locked runtime question policy")
        slot = row["image_id"], row["question_id"]
        require(slot in slots and slot not in policies, "locked policy slot is missing or duplicated")
        try:
            policy = None if row["policy_mode"] is None else c.PolicyMode(row["policy_mode"])
            intent = LookupIntent(LookupKind(row["lookup_kind"]), tuple(row["named_mentions"]))
        except (ValueError, TypeError) as exc:
            raise c.ContractError("invalid locked question policy or lookup intent") from exc
        require(policy is c.PolicyMode.BREED_CONTEXT_ALLOWED or intent.kind is LookupKind.NOT_NEEDED,
                "locked lookup intent exceeds the allowed question policy", c.ErrorCode.POLICY_BLOCKED)
        policies[slot] = policy, intent
    require(policies.keys() == slots.keys(), "locked question policy must cover every planned slot")
    return policies


def locked_profile(common: dict, limits: AssistantLimits) -> c.ApprovedProfile:
    return c.ApprovedProfile(
        profile_id=common["profile_id"], model=QWEN_MODEL, tokenizer_revision=QWEN_REVISION,
        config_sha256=common["profile_config_sha256"], device=common["device"], dtype=common["dtype"],
        limits=limits.as_dict(), approval_ref=common["profile_approval_ref"],
    )


def paired_input_sha256(entries) -> str | None:
    """Check the actual common processor output for both prepared answers."""
    require(entries["A"].evidence is None or entries["A"].evidence.kb_tokens == 0,
            "E14-A prepared inputs contain KB tokens", c.ErrorCode.POLICY_BLOCKED)
    digests = {entry.evidence.shared_inputs_sha256 for entry in entries.values() if entry.evidence is not None}
    require(len(digests) <= 1, "processed E14 common inputs differ between branches", c.ErrorCode.TOKEN_TRUNCATION)
    fatal = next((entry.error for entry in entries.values() if entry.error in SERIOUS), None)
    require(fatal is None, "formal pair failed before model dispatch", fatal)
    return next(iter(digests), None)


def _skip_slot(journals, image_id, question_id, code, entries=None):
    for variant, journal in journals.items():
        entry = entries[variant] if entries is not None else None
        skipped = skipped_attempt(journal, image_id, question_id, ANSWER_STAGE, code, stage="pre_dispatch", entry=entry)
        make_trace(journal, image_id, question_id, skipped)


def run_formal_pair(
    a: FormalRunInput,
    b: FormalRunInput,
    *,
    pair: e.E14PairLock,
    question_policy: bytes,
    release: AssistantKnowledge,
    backend: E14Backend,
    load_rgb: Callable[[str, str, int], c.ValidatedRgb],
    output_root: Path,
    torch=None,
    process=None,
) -> tuple[e.RunProvenance, e.RunProvenance]:
    """Run the locked cohort with private incremental evidence.

    The independent caller provides both approved runs and native shared input
    hashes, verified H3 artifacts, and a scoped RGB loader that verifies source
    bytes by digest before decoding. The loader only receives an image ref,
    digest and pixel limit. The caller owns the backend and output store.
    """
    start = utc()
    trusted = {item.trusted.provenance.eval_ref: item.trusted for item in (a, b)}
    runs = tuple(replace(item.trusted.provenance, execution_status=e.RunExecutionStatus.RUNNING,
                         started_at=start, finished_at=None) for item in (a, b))
    require((runs[0].eval_ref, runs[1].eval_ref) == (pair.a, pair.b)
            and all(run.phase is e.RunPhase.FORMAL for run in runs)
            and pair.answer_stage is ANSWER_STAGE and not pair.shared_extraction,
            "approved formal Single-pass pair required", c.ErrorCode.POLICY_BLOCKED)
    # Empty evidence still admits both runs against independent lock/provenance
    # and shared cohort pins. It cannot be mistaken for a completed run.
    e.validate_e14_evidence((), (), runs=runs, trusted_runs=trusted, captures={}, pair=pair)
    for item, run in zip((a, b), runs, strict=True):
        c.verify_sha256(item.config, run.config_sha256)
        e.verify_run_artifacts(run, item.artifacts)
    common, knowledge, limits = _check_configs(a.config, b.config, status="locked")
    manifest = a.trusted.manifest
    require(manifest.scope == b.trusted.manifest.scope
            and common["lock_ref"] == runs[0].lock_ref
            and common["manifest_sha256"] == manifest.manifest_sha256
            and common["questions_sha256"] == manifest.questions_sha256
            and common["annotations_sha256"] == manifest.annotations_sha256
            and common["rubric_version"] == runs[0].rubric_version
            and common["mapping_sha256"] == runs[0].mapping_sha256 == release.mapping.mapping_sha256,
            "locked configuration, H3, and approved scope pins differ", c.ErrorCode.HASH_MISMATCH)
    require(knowledge["release_manifest_sha256"] == release.manifest_sha256
            and knowledge["snapshot_sha256"] == runs[1].kb_sha256 == release.knowledge.kb_sha256
            and b.trusted.knowledge == release.knowledge,
            "E14-B KB release differs from the approved snapshot", c.ErrorCode.HASH_MISMATCH)
    policies = _locked_policies(question_policy, common["policy_plan_sha256"], manifest.questions)
    profile = locked_profile(common, limits)
    require(runs[0].profiles == (e.RunProfileRef(profile_id=profile.profile_id, model=profile.model),),
            "assistant profile differs from the approved runs", c.ErrorCode.HASH_MISMATCH)
    client = AssistantKnowledgeClient(release, trusted_profile=profile, tokenizer=backend)

    output_root = Path(output_root).resolve()
    folders = tuple((output_root / run.eval_ref.experiment_id / run.eval_ref.run_id).resolve() for run in runs)
    require(not output_root.is_relative_to(ROOT) and all(folder.is_relative_to(output_root) and not folder.exists()
                                                        for folder in folders),
            "formal evidence requires new run directories in the private store", c.ErrorCode.POLICY_BLOCKED)
    image_ids = sorted(manifest.images)
    random.Random(common["order_seed"]).shuffle(image_ids)
    journals = {}
    status = e.RunExecutionStatus.FAILED
    finish = None
    try:
        for variant, run, folder, item in zip(VARIANTS, runs, folders, (a, b), strict=True):
            journals[variant] = open_journal(folder, PIPELINE, variant, run, "run_config.yaml", item.config)
        for image_index, image_id in enumerate(image_ids):
            image_row = manifest.images[image_id]
            rgb = None
            for question_index, question_id in enumerate(sorted(image_row.question_ids)):
                slot = image_id, question_id
                policy, intent = policies[slot]
                if policy is None:
                    _skip_slot(journals, image_id, question_id, c.ErrorCode.POLICY_BLOCKED)
                    continue
                try:
                    if rgb is None:
                        rgb = load_rgb(image_row.image_ref, image_row.image_digest, limits.max_image_pixels)
                    projection = e.project_runtime_input(manifest, image_id=image_id, image=rgb,
                                                         operation=ANSWER_STAGE, question_id=question_id)
                except (OSError, c.ContractError) as exc:
                    code = exc.code if isinstance(exc, c.ContractError) else c.ErrorCode.INVALID_INPUT
                    _skip_slot(journals, image_id, question_id, code)
                    raise

                entries = {variant: prep(client._bind, backend, profile, limits, journal.ref,
                                          projection, policy, intent, None)
                           for variant, journal in journals.items()}
                expected = pair.shared_inputs[slot]
                try:
                    actual = paired_input_sha256(entries)
                    require(actual is None or actual == expected, "processed E14 common inputs differ from the paired lock",
                            c.ErrorCode.TOKEN_TRUNCATION)
                except c.ContractError as exc:
                    _skip_slot(journals, image_id, question_id, exc.code, entries)
                    raise

                ab_order = VARIANTS if (image_index + question_index) % 2 == 0 else VARIANTS[::-1]
                for variant in ab_order:
                    journal = journals[variant]
                    attempt = execute(backend, profile, journal, entries[variant], image_id, question_id,
                                      ANSWER_STAGE, torch=torch, process=process)
                    make_trace(journal, image_id, question_id, attempt)
                    require(attempt.reason not in SERIOUS, "formal pair stopped on a resource or integrity error",
                            attempt.reason)
        finish = utc()
        completed = tuple(replace(run, execution_status=e.RunExecutionStatus.COMPLETED, finished_at=finish) for run in runs)
        e.validate_e14_evidence(
            [trace for journal in journals.values() for trace in journal.traces],
            [stage for journal in journals.values() for stage in journal.invocations],
            runs=completed, trusted_runs=trusted, pair=pair,
            captures={ref: capture for journal in journals.values() for ref, capture in journal.captures.items()},
        )
        for journal in journals.values():
            hashes = {}
            for name, rows in zip(REVIEW_INPUT_FILES, (journal.traces, journal.invocations), strict=True):
                hashes[name] = digest(b"".join(c.encode_record(row) + b"\n" for row in rows))
                c.verify_sha256((journal.root / name).read_bytes(), hashes[name])
            atomic_json(journal.root / REVIEW_HASHES_FILE, hashes)
            invocations = [row for row in journal.attempts if row["model_invoked"]]
            successes = [row for row in invocations if row["outcome"] == c.BranchOutcome.OK.value]
            atomic_json(journal.root / BENCHMARK_FILE, {
                "measured_invocations": len(invocations), "failed_invocations": len(invocations) - len(successes),
                "pre_dispatch_slots": len(journal.attempts) - len(invocations),
                "validated_answer_ms": distribution(row["total_latency_ms"] for row in successes),
                "retrieval_bind_ms": distribution(row["bind_ms"] for row in successes),
                "generation_ms": distribution(row["generation_ms"] for row in successes),
                "peak_vram_mib": max((row["peak_vram_allocated_mib"] for row in invocations
                                      if row["peak_vram_allocated_mib"] is not None), default=None),
                "peak_working_set_mib": max((row["peak_working_set_mib"] for row in invocations
                                             if row["peak_working_set_mib"] is not None), default=None),
            })
        status = e.RunExecutionStatus.COMPLETED
        return completed
    except KeyboardInterrupt:
        status = e.RunExecutionStatus.ABORTED
        raise
    finally:
        finish = finish or utc()
        for journal in journals.values():
            terminal = replace(journal.provenance, execution_status=status, finished_at=finish)
            append_record(journal.root / "run_events.ndjson", terminal)
            atomic_json(journal.root / "run_provenance.json", obj(terminal))
