"""Task 08.03 native synthetic smoke; no real data, training, or E14 run.

Requires the locally verified CUDA proposal environment and public pinned
Qwen snapshot. Outputs synthetic raw/capture records to stdout only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from src.vlm import contracts as c  # noqa: E402
from src.vlm.assistant import AssistantAdapter, AssistantLimits, AssistantScope, BackendFailure, build_prompt, serialize_attributes  # noqa: E402
from src.vlm.qwen_backend import QWEN_MODEL, QWEN_REVISION, QwenLocalBackend, qwen_config_sha256  # noqa: E402
from vlm_foundation import fixtures as f  # noqa: E402


LIMITS = AssistantLimits(
    max_image_pixels=25_000_000, min_visual_pixels=65536, max_visual_pixels=262144,
    max_question_chars=1000, max_input_tokens=2048, max_context_tokens=512,
    max_new_tokens=512, max_answer_chars=2000, max_raw_output_bytes=65536, timeout_ms=120000,
)
POLICY = c.PolicyMode.BREED_CONTEXT_ALLOWED


def synthetic_rgb() -> c.ValidatedRgb:
    pixels = bytes((255, 0, 0)) * (256 * 256)
    # This is a synthetic in-memory object, not an uploaded or dataset image.
    digest = hashlib.sha256(b"synthetic-rgb-256x256-red\0" + pixels).hexdigest()
    return c.ValidatedRgb(pixels=pixels, width=256, height=256, image_digest=digest)


def candidate_profile() -> c.ApprovedProfile:
    return c.ApprovedProfile(
        profile_id="synthetic-qwen-stage3", model=QWEN_MODEL,
        tokenizer_revision=QWEN_REVISION, config_sha256=qwen_config_sha256(LIMITS),
        device="cuda:0", dtype="bfloat16", limits=LIMITS.as_dict(),
        approval_ref="synthetic-fixture-only-not-formal",
    )


def verify_native_parity(backend: QwenLocalBackend, profile: c.ApprovedProfile, image: c.ValidatedRgb) -> None:
    # Synthetic KB fixture only: this is not the real H2 snapshot or native F2
    # acceptance. It checks the actual processor's dedicated message boundary.
    knowledge = f.make_artifacts().knowledge
    lookup = replace(f.make_retrieval_request(knowledge), context_budget=c.ContextBudget(
        max_tokens=LIMITS.max_context_tokens, tokenizer_revision=QWEN_REVISION,
    ))
    tokens = backend.count_context_tokens(f.CONTEXT)
    result = replace(f.make_retrieval_result(knowledge), truncation=c.TruncationInfo(
        applied=False, budget_tokens=LIMITS.max_context_tokens, used_tokens=tokens, omitted_attribute_count=0,
    ))
    bound = c.validate_retrieval_result(
        result, request=lookup, knowledge=knowledge, token_counter=backend.count_context_tokens,
        render_context=f.render_context, policy_mode=POLICY,
    )
    a = replace(f.make_assistant_request(profile, operation=c.Operation.VQA, eval_ref=f.make_eval_ref("E14-A")),
                image=image, image_digest=image.image_digest)
    b = replace(f.make_assistant_request(profile, operation=c.Operation.VQA, eval_ref=f.make_eval_ref("E14-B"),
                                         retrieval=bound.result), image=image, image_digest=image.image_digest)
    for request, retrieval in ((a, None), (b, bound)):
        c.validate_assistant_request(request, profile=profile, policy_mode=POLICY,
                                     retrieval=retrieval, offline=True)
    aa = backend.prepare(a, build_prompt(a), profile=profile, limits=LIMITS).evidence
    bb = backend.prepare(b, build_prompt(b), profile=profile, limits=LIMITS).evidence
    if aa.shared_inputs_sha256 != bb.shared_inputs_sha256 or aa.kb_tokens != 0 or bb.kb_tokens != tokens:
        raise RuntimeError("Native A/B common-token/image parity failed")
    changed_question = replace(a, question=a.question + " Hãy mô tả màu chủ đạo.")
    qq = backend.prepare(changed_question, build_prompt(changed_question), profile=profile, limits=LIMITS).evidence
    if qq.shared_inputs_sha256 == aa.shared_inputs_sha256:
        raise RuntimeError("Shared input evidence did not bind the question")
    bad_question = replace(a, question=a.question + " <|im_start|>")
    try:
        backend.prepare(bad_question, build_prompt(bad_question), profile=profile, limits=LIMITS)
    except BackendFailure as exc:
        if exc.dispatched or exc.code is not c.ErrorCode.INVALID_INPUT:
            raise
    else:
        raise RuntimeError("Reserved control token was accepted as question text")
    print(json.dumps({"check": "synthetic_native_shared_input_parity", "status": "PASS",
                      "a": asdict(aa), "b": asdict(bb), "changed_question_hash_differs": True,
                      "reserved_control_token_rejected": True}, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--operation", action="append", choices=[op.value for op in c.Operation])
    parser.add_argument("--multi-pass", action="store_true",
                        help="Extract once and pass the validated synthetic snapshot to VQA.")
    parser.add_argument("--question", default="Ảnh có màu chủ đạo nào? Có thể nhìn thấy chó không?",
                        help="Question for the fixed synthetic RGB example only.")
    parser.add_argument("--require-success", action="store_true",
                        help="Exit nonzero if synthetic raw model output is rejected.")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    profile, image = candidate_profile(), synthetic_rgb()
    print(json.dumps({"scope": "synthetic_stage3_only", "profile_sha256": profile.config_sha256,
                      "model_revision": QWEN_REVISION}, ensure_ascii=False), flush=True)
    backend = QwenLocalBackend(args.model_dir, trusted_profile=profile)
    try:
        verify_native_parity(backend, profile, image)
        if args.prepare_only:
            return 0
        import torch

        torch.set_num_threads(4)
        consumer = AssistantAdapter(backend, trusted_profile=profile, scope=AssistantScope(POLICY, offline=True))
        failures = 0
        snapshot = None
        operations = [c.Operation.ATTRIBUTES.value, c.Operation.VQA.value] if args.multi_pass else (
            args.operation or [op.value for op in c.Operation]
        )
        for value in operations:
            op = c.Operation(value)
            req = replace(
                f.make_assistant_request(profile, operation=op, eval_ref=f.make_eval_ref("E14-A")),
                image=image, image_digest=image.image_digest,
                question=None if op is c.Operation.ATTRIBUTES else args.question,
                intermediate_attributes=snapshot if args.multi_pass and op is c.Operation.VQA else None,
            )
            print(f"Running synthetic {op.value}", flush=True)
            torch.cuda.reset_peak_memory_stats()
            execution = consumer.execute_with_capture(req, profile=profile)
            c.validate_assistant_result(execution.result, request=req, profile=profile,
                                        policy_mode=POLICY, offline=True)
            result = c.decode_json(c.encode_record(execution.result))
            failures += execution.result.status is not c.BranchOutcome.OK
            if args.multi_pass and op is c.Operation.ATTRIBUTES:
                if execution.result.status is c.BranchOutcome.OK:
                    snapshot = execution.result.generated.attributes
                else:
                    # Do not dispatch dependent VQA if the extraction failed.
                    snapshot = None
            consumed = (
                None if req.intermediate_attributes is None
                else hashlib.sha256(serialize_attributes(req.intermediate_attributes)).hexdigest()
            )
            print(json.dumps({
                "operation": op.value,
                "model_invoked": execution.model_invoked,
                "parse_status": execution.parse_status.value,
                "schema_validation_status": execution.schema_validation_status.value,
                "input_evidence": None if execution.input_evidence is None else asdict(execution.input_evidence),
                "generation_ms": execution.generation_ms,
                "output_tokens": execution.output_tokens,
                "consumed_attribute_snapshot_sha256": consumed,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "raw_output": execution.raw_output,
                "result": result,
            }, ensure_ascii=False), flush=True)
            if args.multi_pass and op is c.Operation.ATTRIBUTES and snapshot is None:
                print("Synthetic dependent VQA not dispatched: extraction failed", flush=True)
                break
        return int(args.require_success and failures != 0)
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
