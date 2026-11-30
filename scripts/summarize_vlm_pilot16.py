"""Aggregate the selected local development pipeline across two disjoint subruns.

Does not reassign run IDs or pretend that the selected comparison subset is an
independent validation set. Scorer-only draft references are opened only after
both local subruns have terminated with paired Contract 06 validation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm import contracts as c, evidence as e  # noqa: E402
from scripts.summarize_vlm_pilot import (ANNOTATION_PIN, QUESTIONS_PIN, check, collect_runs,
    create_draft_packet, extraction_summary, index, json_bytes, pair_summary, read_json,
    read_lines, sha, slot, summarize_condition, write_report)  # noqa: E402


def load_subrun(root, mode):
    mapping = read_json(root / "run_map.json")
    check(mapping["execution_mode"] == mode and mapping["image_count"] == 8 and mapping["question_count"] == 24,
          "wrong reduced pilot subrun scope")
    qraw = (root / "execution_questions.ndjson").read_bytes()
    check(sha(qraw) == mapping["execution_questions_sha256"], "subrun question byte pin mismatch")
    questions = index(read_lines(root / "execution_questions.ndjson", e.Question), slot)
    image_counts = Counter(q.image_id for q in questions.values())
    check(len(questions) == 24 and len(image_counts) == 8 and set(image_counts.values()) == {3},
          "reduced subrun questions must be 8x3")
    final, _, runs, invocations = collect_runs(root, set(questions))
    return mapping, questions, final, runs, invocations


def merge_distinct(a, b, message):
    check(not (a.keys() & b.keys()), message)
    return {**a, **b}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison-root", type=Path, required=True)
    p.add_argument("--continuation-root", type=Path, required=True)
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, help="new private directory for a replayed Pilot-16 aggregate")
    args = p.parse_args()
    comp, cont, pilot = (x.resolve(strict=True) for x in (args.comparison_root, args.continuation_root, args.pilot_root))
    output = args.output_dir.resolve() if args.output_dir is not None else cont / "pilot16_aggregate"
    check(not output.exists(), "preserve previous aggregate")
    cm, cq, cf, cr, ci = load_subrun(comp, "comparison")
    tm, tq, tf, tr, ti = load_subrun(cont, "selected-continuation")
    selection_bytes = (comp / "technical_selection.json").read_bytes()
    selection = c.decode_json(selection_bytes)
    check(selection["state"] == "TECHNICAL_SELECTION_READY" and selection["comparison_group"] == comp.name
          and selection["technical_metrics_sha256"] == sha((comp / "comparison_technical_metrics.json").read_bytes())
          and (cont / "comparison_selection.json").read_bytes() == selection_bytes
          and tm["comparison_selection_sha256"] == sha(selection_bytes), "selection evidence mismatch")
    selected = selection["selected_pipeline"]
    check(selected in ("single_pass", "multi_pass") and tm["selected_pipeline"] == selected and tm["pipelines"] == [selected],
          "continuation differs from selected pipeline")
    for key in ("base_config_sha256", "profile_config_sha256", "original_pending_manifest_sha256"):
        check(cm[key] == tm[key] == selection[key], f"subrun shared pin differs: {key}")
    plan_raw = (cont / "pilot16_plan.json").read_bytes()
    check(sha(plan_raw) == tm["pilot16_plan_sha256"], "reduced plan pin mismatch")
    plan = c.decode_json(plan_raw)
    check(plan["phase"] == "pilot" and plan["formal_enabled"] is False and plan["comparison_group"] == comp.name
          and plan["profile_config_sha256"] == tm["profile_config_sha256"] and plan["base_config_sha256"] == tm["base_config_sha256"]
          and plan["original_pending_manifest_sha256"] == tm["original_pending_manifest_sha256"], "plan or phase mismatch")
    comp_ids, cont_ids = {s[0] for s in cq}, {s[0] for s in tq}
    check(comp_ids == set(plan["comparison_image_ids"]) and cont_ids == set(plan["continuation_image_ids"])
          and not comp_ids & cont_ids and Counter(i[4] for i in comp_ids | cont_ids) == {"I": 10, "O": 3, "N": 3},
          "reduced subruns must be disjoint and exactly 10/3/3")
    questions = merge_distinct(cq, tq, "overlapping question slots")
    check(len(questions) == 48 and len({q.sample_id for q in questions.values()}) == 48, "incomplete Pilot-16 aggregate")
    # Both evaluators are stopped; open scorer data separately only here.
    qraw = (pilot / "questions.ndjson").read_bytes()
    araw = (pilot / "scorer_draft/annotations.ndjson").read_bytes()
    check(sha(qraw) == QUESTIONS_PIN and sha(araw) == ANNOTATION_PIN, "original scorer draft byte pin mismatch")
    original_q = index(read_lines(pilot / "questions.ndjson", e.Question), slot)
    original_a = index(read_lines(pilot / "scorer_draft/annotations.ndjson", e.Annotation), slot)
    check(len(original_q) == len(original_a) == 120 and set(original_q) == set(original_a)
          and all(original_q.get(s) == q for s,q in questions.items()), "aggregate question projection differs from pinned originals")
    annotations = {s: original_a[s] for s in questions}
    # Same device/config; retain distinct cold starts and runtime base source pins.
    ce, te = read_json(comp / "environment.json"), read_json(cont / "environment.json")
    for key in ("python", "platform", "gpu", "gpu_total_mib", "cuda", "device", "dtype", "native_versions", "driver_version"):
        check(ce[key] == te[key], f"non-comparable local environment: {key}")
    invocations = merge_distinct(ci, ti, "invocation references overlap subruns")
    merged = {}
    for variant in ("A", "B"):
        a, b = cr[selected, variant], tr[selected, variant]
        traces = merge_distinct(a["traces"], b["traces"], "duplicate selected response slot")
        attempts = merge_distinct(a["q_attempts"], b["q_attempts"], "duplicate selected attempt slot")
        check(set(traces) == set(attempts) == set(questions) and len({t.response_id for t in traces.values()}) == 48,
              "incomplete selected aggregate condition")
        merged[selected, variant] = {"traces": traces, "q_attempts": attempts, "attempts": a["attempts"] + b["attempts"],
            "invocations": merge_distinct(a["invocations"], b["invocations"], "duplicate selected invocation"),
            "captures": merge_distinct(a["captures"], b["captures"], "duplicate selected capture")}
    multi = merged.get(("multi_pass", "A"))
    ex_attempts = index((r for r in multi["attempts"] if r["operation"] == "attributes"), lambda r:r["image_id"]) if multi else {}
    check(multi is None or set(ex_attempts) == comp_ids | cont_ids, "incomplete aggregate extraction coverage")
    conditions = {pipe + "_" + variant: summarize_condition((pipe, variant), run, questions, annotations, invocations, ex_attempts)
                  for (pipe, variant), run in merged.items()}
    pairs = [r for root in (comp, cont) for r in read_lines(root / "paired_inputs.ndjson") if r["pipeline"] == selected]
    checks = {"comparison": cf["paired_contract_validation"], "continuation": tf["paired_contract_validation"]}
    report = {"run_group": "pilot16-aggregate:" + cont.name, "state": "COMPLETED_DEVELOPMENT_AGGREGATE", "execution_mode": "pilot16-two-subruns",
        "image_count": 16, "question_count": 48, "question_traces": 96, "planned_question_traces": 96,
        "model_invocations": sum(len(r["invocations"]) for r in merged.values()),
        "workflow_all_invocations_including_nonselected_comparison": cf["model_invocations"] + tf["model_invocations"],
        "elapsed_seconds": cf["elapsed_seconds"] + tf["elapsed_seconds"],
        "scope": "development only; selection subset reused; no independent validation, formal metrics, or deployment acceptance",
        "selected_pipeline": selected, "profile_config_sha256": tm["profile_config_sha256"], "plan_sha256": sha(plan_raw),
        "subrun_groups": {"comparison": comp.name, "continuation": cont.name}, "subrun_image_ids": {"comparison": sorted(comp_ids), "continuation": sorted(cont_ids)},
        "subrun_eval_refs": {name: [obj["run_id"] for obj in mapping["runs"] if obj["pipeline"] == selected] for name,mapping in (("comparison",cm),("continuation",tm))},
        "draft_annotations_sha256": ANNOTATION_PIN, "conditions": conditions,
        "shared_extraction": extraction_summary(multi, 16) if multi else None,
        "pairs": {selected: pair_summary(selected, merged, pairs, set(questions))},
        "paired_contract_validation": checks, "synthetic_warmup": {"comparison":read_json(comp/"synthetic_cold_warmup.json"),"continuation":read_json(cont/"synthetic_cold_warmup.json")},
        "environment": {"comparison":ce,"continuation":te}, "reviewer_labels": "not_run",
        "artifact_hashes": {root.name + "/" + path.relative_to(root).as_posix(): sha(path.read_bytes())
            for root,runs in ((comp,cr),(cont,tr)) for key,run in runs.items() if key[0] == selected for path in run["folder"].glob("*.ndjson")}}
    output.mkdir(exist_ok=False)
    (output / "pilot16_metrics.json").write_bytes(json_bytes(report))
    create_draft_packet(output, merged, questions)
    write_report(output, report)
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("condition", "metric", "numerator", "denominator", "value_percent"))
    for name, metrics in conditions.items():
        for metric, value in metrics.items():
            if type(value) is dict and set(value) == {"numerator", "denominator", "value"}:
                writer.writerow((name, metric, value["numerator"], value["denominator"], value["value"]))
    (output / "pilot16_metrics.csv").write_bytes(stream.getvalue().encode("utf-8"))
    print("PILOT16 AGGREGATE", output, flush=True)
    for name, row in conditions.items():
        print(name, "valid", row["validated_vqa_result_rate"], "draft attributes", row["draft_attribute_match_rate"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
