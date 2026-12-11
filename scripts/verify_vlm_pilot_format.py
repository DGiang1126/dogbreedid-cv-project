"""Small development format regression on three already-screened Pilot-40 photos.

This is prompt calibration, not paired E14 or a complete Pilot-40 evaluation.
It never reads scorer records or formal images, and never repairs raw outputs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_vlm_assistant import PILOT_SCOPE, load_config, new_ref, obj, utc  # noqa: E402
from src.vlm import contracts as c  # noqa: E402
from src.vlm.assistant import AssistantAdapter, PROMPT_VERSION  # noqa: E402
from src.vlm.assistant_knowledge import AssistantKnowledgeClient, LookupIntent, LookupKind, load_assistant_knowledge  # noqa: E402
from src.vlm.pilot_assistant import digest, load_local_pilot_corpus, require  # noqa: E402
from src.vlm.qwen_backend import QwenLocalBackend  # noqa: E402


# The three fixed cases include one canonical dog, one outside-scope dog and
# one non-dog from the previous feasibility prefix. Separate calibration only.
CASES = (
    ("P40-I04", None, "A", c.Operation.ATTRIBUTES),
    ("P40-I04", "Q01", "A", c.Operation.ATTRIBUTES_AND_VQA),
    ("P40-I04", "Q03", "B", c.Operation.ATTRIBUTES_AND_VQA),
    ("P40-I04", "Q01", "A", c.Operation.VQA),
    ("P40-I04", "Q03", "B", c.Operation.VQA),
    ("P40-O01", None, "A", c.Operation.ATTRIBUTES),
    ("P40-O01", "Q01", "A", c.Operation.ATTRIBUTES_AND_VQA),
    ("P40-O01", "Q01", "A", c.Operation.VQA),
    ("P40-N02", None, "A", c.Operation.ATTRIBUTES),
    ("P40-N02", "Q01", "A", c.Operation.ATTRIBUTES_AND_VQA),
    ("P40-N02", "Q01", "A", c.Operation.VQA),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--confirm-local-pilot-scope", action="store_true")
    a = p.parse_args()
    _, config, profile, limits = load_config()
    corpus = load_local_pilot_corpus(a.pilot_root, pins=config["input_pins"], revision=config["revision"], image_count=40,
        questions_per_image=3, scope_ref=PILOT_SCOPE, confirmed_local_dev_scope=a.confirm_local_pilot_scope)
    release = load_assistant_knowledge(ROOT, expected_manifest_sha256=config["kb_manifest_sha256"])
    output = a.output.resolve()
    require(not output.exists() and not output.is_relative_to(corpus.root) and not output.is_relative_to(ROOT), "output must be a new private file")
    require(output.parent.is_dir(), "probe output parent missing")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    backend = QwenLocalBackend(a.model_dir, trusted_profile=profile)
    client = AssistantKnowledgeClient(release, trusted_profile=profile, tokenizer=backend)
    refs = {v: new_ref(v, "exploratory") for v in ("A", "B")}
    records = []
    attributes_by_image = {}
    from src.vlm import evidence as e
    try:
        for image_id, qid, variant, operation in CASES:
            rgb = corpus.load_rgb(image_id, max_pixels=limits.max_image_pixels)
            projected = e.project_runtime_input(corpus.manifest, image_id=image_id, image=rgb, operation=operation, question_id=qid)
            question_plan = corpus.intents.get((image_id, qid))
            policy = c.PolicyMode.OBSERVATION_ONLY if question_plan is None else question_plan.policy
            intent = LookupIntent(LookupKind.NOT_NEEDED) if question_plan is None else question_plan.intent
            if operation is c.Operation.VQA and image_id not in attributes_by_image:
                records.append({"image_id": image_id, "question_id": qid, "variant": variant, "operation": operation.value,
                    "status": "blocked_by_extraction", "model_invoked": False, "attribute_count": None, "raw_output": None})
                print(image_id, qid, operation.value, variant, "blocked_by_extraction", flush=True)
                continue
            bound = client.bind(image=projected.image, operation=operation, question=projected.question,
                policy_mode=policy, intent=intent, use_kb=variant == "B", cnn_context=None,
                intermediate_attributes=attributes_by_image.get(image_id) if operation is c.Operation.VQA else None,
                eval_ref=refs[variant], offline=True)
            execution = AssistantAdapter(backend, trusted_profile=profile, scope=bound.scope).execute_with_capture(bound.request, profile=profile)
            result = execution.result
            ok = result.status is c.BranchOutcome.OK
            if ok and operation is c.Operation.ATTRIBUTES:
                attributes_by_image[image_id] = result.generated.attributes
            row = {"image_id": image_id, "question_id": qid, "variant": variant, "operation": operation.value,
                "status": result.status.value, "model_invoked": execution.model_invoked, "parse_status": execution.parse_status.value,
                "schema_status": execution.schema_validation_status.value, "raw_output": execution.raw_output,
                "validated_result": obj(result) if ok else None, "error_code": None if ok else result.error.code.value,
                "attribute_count": len(result.generated.attributes) if ok else None,
                "input_tokens": None if execution.input_evidence is None else execution.input_evidence.input_tokens,
                "output_tokens": execution.output_tokens,
                "generation_ms": execution.generation_ms, "latency_ms": result.latency_ms,
                "retrieval_status": result.context_provenance.retrieval_status.value}
            records.append(row)
            print(image_id, qid, operation.value, variant, row["status"], row["schema_status"], row["attribute_count"], flush=True)
            if not ok and result.error.code in (c.ErrorCode.RESOURCE_EXHAUSTED, c.ErrorCode.MODEL_UNAVAILABLE, c.ErrorCode.HASH_MISMATCH):
                break
    finally:
        backend.close()
        data = {"scope": "development_format_calibration_only_not_pilot_result", "prompt_version": PROMPT_VERSION,
                "profile_sha256": profile.config_sha256, "config_sha256": digest((ROOT / "configs/experiments/e14_pilot40.json").read_bytes()),
                "completed_at": utc(), "planned_cases": len(CASES), "records": records}
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    passed = len(records) == len(CASES) and all(row["status"] == "ok" and row["attribute_count"] == (0 if row["operation"] == "vqa" else 8) for row in records)
    print("FORMAT_PROBE", "PASS" if passed else "REVIEW_REQUIRED", flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
