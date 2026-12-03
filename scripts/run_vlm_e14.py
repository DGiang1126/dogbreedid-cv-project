"""File-based, offline entry point for the locked E14-A/B handoff."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import json
from math import isqrt
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vlm import contracts as c, evidence as e  # noqa: E402
from src.vlm.assistant import AssistantAdapter, AssistantLimits, BackendFailure  # noqa: E402
from src.vlm.assistant_knowledge import (  # noqa: E402
    AssistantKnowledge, AssistantKnowledgeClient, LookupIntent, LookupKind, load_assistant_knowledge,
)
from src.vlm.pilot_assistant import decode_verified_rgb  # noqa: E402
from src.vlm.qwen_backend import NATIVE_VERSIONS, QwenLocalBackend  # noqa: E402

from scripts.e14_review_inputs import ReviewPlan, adjudication_template, grade_review, read_review_plan, reviewer_template  # noqa: E402
from scripts.evaluate_vlm_assistant import (  # noqa: E402
    SERIOUS, VARIANTS, atomic_json, available_input_digest, digest, json_bytes, new_ref, obj, prep, stamp, utc,
)
from scripts.evaluate_vlm_assistant_formal import (  # noqa: E402
    ANSWER_STAGE, PIPELINE, FormalRunInput, _check_configs, _locked_policies, locked_profile,
    paired_input_sha256, run_formal_pair,
)
from scripts.review_vlm_assistant import (  # noqa: E402
    ReviewBatch, load_completed_review_source, prepare_review_batch, score_review, write_review_batch,
)
from scripts.summarize_vlm_pilot import index, read_lines  # noqa: E402


REQUIRED_FILES = {"config_a", "config_b", "manifest", "questions", "annotations", "audit",
                  "rubric", "question_policy", "review_plan"}
METADATA = {"lock_ref", "scope_ref", "protocol_revision", "git_sha", "environment_ref", "files"}
NATIVE_FORMAL_LOCKED = (
    "native formal E14 is locked for development pending independently verified "
    "approval, protocol lock, and data scope."
)


@dataclass(frozen=True, slots=True)
class E14Handoff:
    lock_sha256: str
    base: Path
    metadata: dict
    artifacts: Mapping[str, bytes]
    manifest: e.ApprovedManifest
    profile: c.ApprovedProfile
    limits: AssistantLimits
    release: AssistantKnowledge
    policies: Mapping[tuple[str, str], tuple]
    review: ReviewPlan

    def bind_runs(self, refs: tuple[c.EvalRef, c.EvalRef], group_id: str) -> tuple[FormalRunInput, FormalRunInput]:
        artifacts = {name: digest(raw) for name, raw in self.artifacts.items()}
        inputs = []
        for variant, ref in zip(VARIANTS, refs, strict=True):
            config = self.artifacts[f"config_{variant.lower()}"]
            kb = self.release.knowledge if variant == "B" else None
            run = e.RunProvenance(
                eval_ref=ref, phase=e.RunPhase.FORMAL, execution_status=e.RunExecutionStatus.RUNNING,
                git_sha=self.metadata["git_sha"], protocol_revision=self.metadata["protocol_revision"],
                lock_ref=self.metadata["lock_ref"], config_sha256=digest(config),
                environment_ref=self.metadata["environment_ref"], mapping_sha256=self.release.mapping.mapping_sha256,
                manifest_sha256=self.manifest.manifest_sha256,
                profiles=(e.RunProfileRef(profile_id=self.profile.profile_id, model=self.profile.model),),
                artifact_hashes=artifacts, started_at=utc(), finished_at=None,
                kb_sha256=kb.kb_sha256 if kb else c.MISSING, rubric_version=self.review.rubric.rubric_version,
                paired_group_id=group_id,
            )
            trusted = e.TrustedRun(provenance=run, manifest=self.manifest, approved_lock_ref=self.metadata["lock_ref"],
                                   knowledge=kb)
            e.validate_run_provenance(run, trusted=trusted)
            inputs.append(FormalRunInput(trusted, config, self.artifacts))
        return inputs[0], inputs[1]


def _inside_file(root: Path, relative: str) -> Path:
    c._require(type(relative) is str and bool(relative.strip()), "missing relative artifact path")
    path = Path(relative)
    c._require(not path.anchor, "artifact path must be relative to the selected root", c.ErrorCode.POLICY_BLOCKED)
    target = (root / path).resolve()
    c._require(target.is_relative_to(root) and target.is_file(), "artifact missing or outside selected root",
               c.ErrorCode.POLICY_BLOCKED)
    return target


def load_e14_handoff(path: Path, expected_sha256: str) -> E14Handoff:
    """Bind independently pinned approval metadata to the local H3 artifacts."""
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    c.verify_sha256(raw, expected_sha256)
    metadata = c.decode_json(raw)
    c._require(type(metadata) is dict and METADATA <= metadata.keys() <= METADATA | {"benchmark_warmups"},
               "unexpected E14 handoff fields")
    c._require(all(type(metadata[key]) is str and metadata[key].strip() for key in METADATA - {"files"}),
               "approved lock, scope, source and environment references are required", c.ErrorCode.POLICY_BLOCKED)
    warmups = metadata.get("benchmark_warmups")
    c._require(warmups is None or type(warmups) is int and warmups >= 0, "invalid locked benchmark warm-up count")
    inventory = metadata["files"]
    c._require(type(inventory) is dict and inventory.keys() == REQUIRED_FILES, "incomplete E14 handoff inventory")
    artifacts = {}
    for name, item in inventory.items():
        c._require(type(item) is dict and item.keys() == {"path", "sha256"}, f"invalid {name} artifact reference")
        c.validate_sha256(item["sha256"])
        artifact = _inside_file(path.parent, item["path"]).read_bytes()
        c.verify_sha256(artifact, item["sha256"])
        artifacts[name] = artifact

    common, knowledge, limits = _check_configs(artifacts["config_a"], artifacts["config_b"], status="locked")
    c._require(common["lock_ref"] == metadata["lock_ref"]
               and common["manifest_sha256"] == inventory["manifest"]["sha256"]
               and common["questions_sha256"] == inventory["questions"]["sha256"]
               and common["annotations_sha256"] == inventory["annotations"]["sha256"]
               and common["policy_plan_sha256"] == inventory["question_policy"]["sha256"],
               "locked A/B configs and handoff pins differ", c.ErrorCode.HASH_MISMATCH)
    images = tuple(e.decode_evidence_record(line) for line in artifacts["manifest"].splitlines())
    c._require(images and all(type(row) is e.VlmEvalImage for row in images),
               "the approved manifest must contain VLM-Eval image records")
    grants = {ref: e.UsageGrant(source=row.source_url, usage_permission=row.usage_permission)
              for ref, row in index(images, lambda row: row.image_ref).items()}
    scope = e.EvaluationScope(scope_ref=metadata["scope_ref"], phase=e.RunPhase.FORMAL, image_grants=grants)
    manifest = e.validate_manifest(
        artifacts["manifest"], expected_sha256=common["manifest_sha256"], scope=scope,
        questions_raw=artifacts["questions"], questions_sha256=common["questions_sha256"],
        annotations_raw=artifacts["annotations"], annotations_sha256=common["annotations_sha256"],
    )
    release = load_assistant_knowledge(ROOT, expected_manifest_sha256=knowledge["release_manifest_sha256"])
    c._require(release.knowledge.kb_sha256 == knowledge["snapshot_sha256"]
               and release.mapping.mapping_sha256 == common["mapping_sha256"],
               "approved KB or mapping differs from the local release", c.ErrorCode.HASH_MISMATCH)
    review = read_review_plan(artifacts["review_plan"], manifest, common["rubric_version"])
    profile = locked_profile(common, limits)
    policies = _locked_policies(artifacts["question_policy"], common["policy_plan_sha256"], manifest.questions)
    artifacts["handoff"] = raw
    return E14Handoff(expected_sha256, path.parent, metadata, artifacts, manifest, profile, limits, release, policies, review)


class ScopedImages:
    def __init__(self, root: Path, image_map: Path | None, handoff: E14Handoff):
        self.root = root.resolve(strict=True)
        self.approved = {row.image_ref: row.image_digest for row in handoff.manifest.images.values()}
        c._require(self.root.is_dir(), "image root must be a directory")
        self.locations = c.decode_json(image_map.read_bytes()) if image_map else {ref: ref for ref in self.approved}
        c._require(type(self.locations) is dict and self.locations.keys() == self.approved.keys(),
                   "image map must match the approved references exactly")

    def read(self, ref: str, expected: str, max_pixels: int) -> c.ValidatedRgb:
        c._require(self.approved.get(ref) == expected, "image is outside the approved manifest", c.ErrorCode.POLICY_BLOCKED)
        path = _inside_file(self.root, self.locations[ref])
        return decode_verified_rgb(path.read_bytes(), expected_sha256=expected, max_pixels=max_pixels)


def _new_refs() -> tuple[c.EvalRef, c.EvalRef]:
    timestamp = stamp()
    return tuple(c.EvalRef(experiment_id=f"E14-{variant}", run_id=f"E14-{variant}_formal_{timestamp}_{uuid4()}")
                 for variant in VARIANTS)


def _pair(group: str, refs: tuple[c.EvalRef, c.EvalRef], digests: Mapping[tuple[str, str], str]) -> e.E14PairLock:
    return e.E14PairLock(paired_group_id=group, a=refs[0], b=refs[1], answer_stage=ANSWER_STAGE,
                         shared_extraction=False, shared_inputs=digests)


def preflight_pair(handoff: E14Handoff, refs, backend, load_rgb) -> tuple[dict, ...]:
    """Measure native input parity on the approved projection before dispatch."""
    client = AssistantKnowledgeClient(handoff.release, trusted_profile=handoff.profile, tokenizer=backend)
    rows = []
    for image_id in sorted(handoff.manifest.images):
        image = handoff.manifest.images[image_id]
        rgb = None
        for question_id in sorted(image.question_ids):
            key = image_id, question_id
            policy, intent = handoff.policies[key]
            row = {"image_id": image_id, "question_id": question_id, "sha256": available_input_digest(PIPELINE, key),
                   "verified_both": False, "errors": {}}
            if policy is None:
                row["errors"] = dict.fromkeys(VARIANTS, c.ErrorCode.POLICY_BLOCKED.value)
            else:
                if rgb is None:
                    rgb = load_rgb(image.image_ref, image.image_digest, handoff.limits.max_image_pixels)
                projection = e.project_runtime_input(handoff.manifest, image_id=image_id, image=rgb,
                                                     operation=ANSWER_STAGE, question_id=question_id)
                entries = {
                    variant: prep(client._bind, backend, handoff.profile, handoff.limits, ref,
                                  projection, policy, intent, None)
                    for variant, ref in zip(VARIANTS, refs, strict=True)
                }
                actual = paired_input_sha256(entries)
                row["sha256"] = row["sha256"] if actual is None else actual
                row["verified_both"] = all(entry.evidence is not None for entry in entries.values())
                row["errors"] = {v: entry.error.value for v, entry in entries.items() if entry.error is not None}
            rows.append(row)
    return tuple(rows)


def _run_pair_inputs(handoff, run_dir):
    record = c.decode_json(_inside_file(run_dir, "run_pair.json").read_bytes())
    c._require(type(record) is dict and record.keys() == {"handoff_sha256", "group_id", "eval_refs", "preflight"}
               and record["handoff_sha256"] == handoff.lock_sha256, "run pair belongs to a different handoff",
               c.ErrorCode.HASH_MISMATCH)
    ordered = record["eval_refs"]
    c._require(type(ordered) is list and len(ordered) == 2, "run pair must contain both eval refs")
    refs = tuple(c.EvalRef(**ref) for ref in ordered)
    c._require(type(record["preflight"]) is list, "run pair requires native preflight rows")
    rows = index(record["preflight"], lambda row: (row["image_id"], row["question_id"]))
    c._require(rows.keys() == handoff.manifest.questions.keys(), "run pair preflight and approved question scope differ")
    pair = _pair(record["group_id"], refs, {slot: row["sha256"] for slot, row in rows.items()})
    a, b = handoff.bind_runs(refs, pair.paired_group_id)
    return pair, {item.trusted.provenance.eval_ref: item.trusted for item in (a, b)}


def verify_source_commit(handoff: E14Handoff) -> None:
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    c._require(revision == handoff.metadata["git_sha"], "checkout differs from the locked Git revision",
               c.ErrorCode.HASH_MISMATCH)


@contextmanager
def native_backend(model_dir: Path, profile: c.ApprovedProfile, run_dir: Path):
    raise c.ContractError(NATIVE_FORMAL_LOCKED, c.ErrorCode.POLICY_BLOCKED)

    # Preserve the native implementation for a future authorized research revision.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"
    import psutil
    import torch
    c._require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 is unavailable",
               c.ErrorCode.MODEL_UNAVAILABLE)
    free, total = torch.cuda.mem_get_info(0)
    environment = {
        "python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
        "system_ram_mib": psutil.virtual_memory().total / 2**20, "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": total / 2**20, "gpu_free_mib_before_load": free / 2**20, "cuda": torch.version.cuda,
        "native_versions": dict(NATIVE_VERSIONS), "device": profile.device, "dtype": profile.dtype,
    }
    try:
        command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        driver = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
        environment["driver_version"] = driver.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        environment["driver_version"] = None
    atomic_json(run_dir / "environment.json", environment)
    backend = QwenLocalBackend(model_dir, trusted_profile=profile)
    try:
        yield backend, torch, psutil.Process()
    finally:
        backend.close()


def _require_fixture_backend(backend_factory) -> None:
    c._require(backend_factory is not None and backend_factory is not native_backend,
               NATIVE_FORMAL_LOCKED, c.ErrorCode.POLICY_BLOCKED)


def _measure_startup(handoff, backend, torch, process, run_dir):
    count = handoff.metadata.get("benchmark_warmups")
    if count is None or torch is None:
        return
    profile = handoff.profile
    torch.cuda.reset_peak_memory_stats(0)
    started = perf_counter()
    backend.preload(profile=profile)
    load_ms = 1000 * (perf_counter() - started)
    report = {
        "weight_load_ms_after_processor_preflight": load_ms,
        "weight_load_peak_vram_mib": torch.cuda.max_memory_allocated(0) / 2**20,
        "weight_load_rss_mib": process.memory_info().rss / 2**20,
        "synthetic_requests": [],
    }
    side = min(256, isqrt(handoff.limits.max_image_pixels))
    pixels = bytes((160, 64, 32)) * (side * side)
    rgb = c.ValidatedRgb(width=side, height=side, pixels=pixels, image_digest=digest(pixels))
    client = AssistantKnowledgeClient(handoff.release, trusted_profile=profile, tokenizer=backend)
    bound = client.bind(image=rgb, operation=ANSWER_STAGE, question="Ảnh có màu chủ đạo gì?",
                        policy_mode=c.PolicyMode.OBSERVATION_ONLY, intent=LookupIntent(LookupKind.NOT_NEEDED),
                        use_kb=False, eval_ref=new_ref("A", "exploratory"), offline=True)
    adapter = AssistantAdapter(backend, trusted_profile=profile, scope=bound.scope)
    for i in range(1 + count):
        torch.cuda.reset_peak_memory_stats(0)
        execution = adapter.execute_with_capture(bound.request, profile=profile)
        code = execution.result.error.code if execution.result.status is not c.BranchOutcome.OK else None
        report["synthetic_requests"].append({
            "stage": "cold" if i == 0 else "warmup", "invoked": execution.model_invoked,
            "outcome": execution.result.status.value, "error_code": None if code is None else code.value,
            "latency_ms": execution.result.latency_ms, "generation_ms": execution.generation_ms,
            "peak_vram_mib": torch.cuda.max_memory_allocated(0) / 2**20,
            "rss_mib": process.memory_info().rss / 2**20,
        })
        atomic_json(run_dir / "startup_benchmark.json", report)
        c._require(code not in SERIOUS, "native startup benchmark could not continue", code)


def _run(args, handoff: E14Handoff, backend_factory):
    _require_fixture_backend(backend_factory)
    images = ScopedImages(args.image_root, args.image_map, handoff)
    run_dir = args.run_dir.resolve()
    c._require(not any(run_dir.is_relative_to(root) for root in (ROOT, handoff.base, images.root)),
               "choose a private run directory outside the source and H3 stores", c.ErrorCode.POLICY_BLOCKED)
    refs, group = _new_refs(), "e14-pair-" + uuid4().hex
    a, b = handoff.bind_runs(refs, group)
    run_dir.mkdir(parents=True, exist_ok=False)
    with backend_factory(args.model_dir, handoff.profile, run_dir) as (backend, torch, process):
        print("Checking processed A/B inputs before generation", flush=True)
        rows = preflight_pair(handoff, refs, backend, images.read)
        pair = _pair(group, refs, {(row["image_id"], row["question_id"]): row["sha256"] for row in rows})
        atomic_json(run_dir / "run_pair.json", {"handoff_sha256": handoff.lock_sha256, "group_id": group,
                                               "eval_refs": [obj(ref) for ref in refs], "preflight": rows})
        _measure_startup(handoff, backend, torch, process, run_dir)
        print(f"Running E14-A/B on {len(rows)} locked question slots per branch", flush=True)
        runs = run_formal_pair(
            a, b, pair=pair, question_policy=handoff.artifacts["question_policy"], release=handoff.release,
            backend=backend, load_rgb=images.read, output_root=run_dir, torch=torch, process=process,
        )
    print(f"COMPLETED {len(runs)} runs in {run_dir}", flush=True)
    return 0


def _write_new(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(raw)


def _write_template(path: Path, raw: bytes) -> None:
    try:
        _write_new(path, raw)
    except FileExistsError:
        c._require(path.is_file() and path.read_bytes() == raw, "review template already contains different data")


def _forms(rows) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8") for row in rows)


def _review(args, handoff: E14Handoff):
    run_dir, review_dir = args.run_dir.resolve(strict=True), args.review_dir.resolve()
    pair, trusted = _run_pair_inputs(handoff, run_dir)
    source = load_completed_review_source(run_dir, pair=pair, trusted_runs=trusted)
    plan = handoff.review
    blinded = review_dir / "responses.ndjson"
    private = run_dir / "review_private" / "response_index.ndjson"
    if args.action == "packets":
        c._require(not review_dir.is_relative_to(run_dir) and not run_dir.is_relative_to(review_dir),
                   "reviewer files and private evidence require distinct folders")
        batch = prepare_review_batch(source, rubric=plan.rubric, review_image_refs=plan.image_refs,
                                     shuffle_seed=plan.shuffle_seed)
        write_review_batch(batch, blinded_file=blinded, private_index_file=private)
        for i, reviewer in enumerate(plan.rubric.reviewer_ids, start=1):
            _write_template(review_dir / f"reviewer_{i}_blank.ndjson", _forms(reviewer_template(batch, plan.rubric, reviewer)))
        print(f"PACKETS {len(batch.blinded)} reviewable responses in {review_dir}")
        return 0

    batch = ReviewBatch(tuple(read_lines(private, e.ResponseIndex)), tuple(read_lines(blinded, e.BlindedResponse)))
    labels = []
    for path, reviewer in zip((args.labels_1, args.labels_2), plan.rubric.reviewer_ids, strict=True):
        rows = read_lines(path, e.ReviewerLabel)
        c._require(all(row.reviewer_id == reviewer for row in rows), "review file contains the wrong reviewer ID")
        labels.extend(rows)
    decisions = read_lines(args.adjudications, e.AdjudicatedLabel) if args.adjudications else ()
    retrieval_slots = frozenset(slot for slot, (policy, intent) in handoff.policies.items()
                                if policy is c.PolicyMode.BREED_CONTEXT_ALLOWED and intent.kind is not LookupKind.NOT_NEEDED)
    report = score_review(source, batch, labels, decisions, rubric=plan.rubric, review_image_refs=plan.image_refs,
                          judge=grade_review, agreement_weights=plan.agreement_weights,
                          retrieval_required_slots=retrieval_slots)
    report["handoff_sha256"] = handoff.lock_sha256
    _write_new(args.report, json_bytes(report))
    if report["status"] == "AWAITING_ADJUDICATION":
        template = args.report.with_name(args.report.stem + "_adjudication_blank.ndjson")
        _write_template(template, _forms(adjudication_template(report["pending_response_ids"], labels, plan.rubric)))
        print(f"AWAITING_ADJUDICATION {len(report['pending_response_ids'])} responses. Template {template}")
        return 3
    print(f"SCORED {args.report}")
    return 0


def main(argv=None, *, backend_factory=None, source_check=verify_source_commit):
    """Run the synthetic handoff workflow with an explicit Python fixture backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "run", "packets", "score"):
        child = commands.add_parser(action)
        child.add_argument("--handoff", type=Path, required=True, help="local file inventory for the approved staged lock")
        child.add_argument("--lock-sha256", required=True, help="independently supplied SHA-256 of the handoff inventory")
        if action in ("check", "run"):
            child.add_argument("--image-root", type=Path, required=action == "run")
            child.add_argument("--image-map", type=Path, help="optional JSON mapping of approved image refs to relative files")
        if action != "check":
            child.add_argument("--run-dir", type=Path, required=True)
        if action == "run":
            child.add_argument("--model-dir", type=Path, required=True)
        if action in ("packets", "score"):
            child.add_argument("--review-dir", type=Path, required=True)
        if action == "score":
            child.add_argument("--labels-1", type=Path, required=True)
            child.add_argument("--labels-2", type=Path, required=True)
            child.add_argument("--adjudications", type=Path)
            child.add_argument("--report", type=Path, required=True, help="new private JSON report path")

    args = parser.parse_args(argv)
    try:
        # CLI callers cannot supply a backend or authorize data by supplying a handoff.
        _require_fixture_backend(backend_factory)
        handoff = load_e14_handoff(args.handoff, args.lock_sha256)
        source_check(handoff)
        if args.action == "check":
            handoff.bind_runs(_new_refs(), "check-only")
            if args.image_root:
                images = ScopedImages(args.image_root, args.image_map, handoff)
                for ref, expected in images.approved.items():
                    images.read(ref, expected, handoff.limits.max_image_pixels)
            else:
                c._require(args.image_map is None, "--image-map requires --image-root")
            print(f"CHECKED {len(handoff.manifest.images)} images, {len(handoff.manifest.questions)} questions. No generation.")
            return 0
        if args.action == "run":
            return _run(args, handoff, backend_factory)
        return _review(args, handoff)
    except (ValueError, OSError, ImportError, KeyError, TypeError, BackendFailure, subprocess.SubprocessError) as exc:
        code = exc.code.value if isinstance(exc, (c.ContractError, BackendFailure)) else type(exc).__name__
        print(f"E14 {code}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("E14 interrupted. The private run directory preserves existing records.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
