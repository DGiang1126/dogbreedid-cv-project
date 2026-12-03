"""Select a local candidate from the predeclared 8-image technical comparison.

No scorer annotations, model inference, or formal approval. This selection only
authorizes the already-confirmed development Pilot-40 technical evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm import contracts as c, evidence as e  # noqa: E402
from scripts.summarize_vlm_pilot import (COMPLETE_ATTRS, check, collect_runs, distribution, index, json_bytes,
    observations_for, read_json, read_lines, sha, slot)  # noqa: E402


def technical_selection(metrics, min_fraction):
    eligible = [p for p, m in metrics.items() if all(row["valid_fraction"] >= min_fraction for row in m["variants"].values())]
    def ranking(pipeline):
        m = metrics[pipeline]
        valid = [row["valid_results"] for row in m["variants"].values()]
        complete = sum(row["complete_attribute_slots"] for row in m["variants"].values())
        latency = m["successful_new_image_latency_ms"]["p50"]
        return min(valid), sum(valid), complete, -(latency if latency is not None else float("inf")), int(pipeline == "single_pass")
    return max(eligible, key=ranking) if eligible else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison-root", type=Path, required=True)
    args = p.parse_args()
    root = args.comparison_root.resolve(strict=True)
    config_raw = (root / "base_config.json").read_bytes()
    config = c.decode_json(config_raw)
    mapping = read_json(root / "run_map.json")
    check(mapping["execution_mode"] == "comparison" and mapping["image_count"] == 8 and mapping["question_count"] == 24
          and set(mapping["pipelines"]) == {"single_pass", "multi_pass"}, "expected exact 8-image comparison")
    qraw = (root / "execution_questions.ndjson").read_bytes()
    check(sha(config_raw) == mapping["base_config_sha256"] and sha(qraw) == mapping["execution_questions_sha256"], "comparison artifact pin mismatch")
    questions = index(read_lines(root / "execution_questions.ndjson", e.Question), slot)
    image_ids = sorted({s[0] for s in questions})
    check(set(image_ids) == set(config["staged_comparison"]["image_ids"]) and len(questions) == 24, "comparison selection changed")
    final, _, runs, invocations = collect_runs(root, set(questions))
    extraction = index((r for r in runs["multi_pass", "A"]["attempts"] if r["operation"] == "attributes"), lambda r:r["image_id"])
    check(len(extraction) == 8, "comparison shared extraction coverage mismatch")
    metrics = {}
    for pipe in ("single_pass", "multi_pass"):
        variants, latencies = {}, []
        for variant in ("A", "B"):
            run = runs[pipe, variant]
            traces, attempts = run["traces"], run["q_attempts"]
            valid = sum(t.validated_model_output is not None for t in traces.values())
            complete = sum({a.attribute_id for a in observations_for(t, invocations, pipe)} == COMPLETE_ATTRS for t in traces.values())
            variants[variant] = {"planned_results": 24, "valid_results": valid, "valid_fraction": valid / 24,
                "complete_attribute_slots": complete, "parse_ok": sum(r["parse_status"] == "ok" for r in attempts.values()),
                "schema_valid": sum(r["schema_validation_status"] == "valid" for r in attempts.values())}
            for key, trace in traces.items():
                if trace.validated_model_output is not None:
                    latency = attempts[key]["total_latency_ms"]
                    check(latency is not None, "validated call missing measured latency")
                    if pipe == "multi_pass":
                        latency += extraction[key[0]]["total_latency_ms"]
                    latencies.append(latency)
        metrics[pipe] = {"variants": variants, "successful_new_image_latency_ms": distribution(latencies)}
    minimum = config["staged_comparison"]["minimum_valid_fraction_each_variant"]
    selected = technical_selection(metrics, minimum)
    technical = {"comparison_group": root.name, "image_ids": image_ids, "questions": 24, "minimum_valid_fraction": minimum,
        "conditions": metrics, "shared_extraction_valid": sum(r["outcome"] == "ok" for r in extraction.values()),
        "shared_extraction_attempted": 8, "selected_pipeline": selected, "elapsed_seconds": final["elapsed_seconds"],
        "rule": config["staged_comparison"]["technical_selection_rule"], "semantic_quality_review": "not independently scored"}
    technical_raw = json_bytes(technical)
    decision = {"state": "TECHNICAL_SELECTION_READY" if selected else "ENGINEERING_FEASIBILITY_BLOCKED",
        "comparison_group": root.name, "comparison_image_ids": image_ids, "selected_pipeline": selected,
        "original_pending_manifest_sha256": mapping["original_pending_manifest_sha256"],
        "base_config_sha256": mapping["base_config_sha256"], "profile_config_sha256": mapping["profile_config_sha256"],
        "technical_metrics_sha256": sha(technical_raw), "scope": "selected local development profile only; not formal lock or deployment approval"}
    for name, raw in (("comparison_technical_metrics.json", technical_raw), ("technical_selection.json", json_bytes(decision))):
        with (root / name).open("xb") as handle:
            handle.write(raw)
    print(technical_raw.decode("utf-8"), flush=True)
    print("SELECTION", selected or "ENGINEERING_FEASIBILITY_BLOCKED", flush=True)
    return 0 if selected else 2


if __name__ == "__main__":
    raise SystemExit(main())
