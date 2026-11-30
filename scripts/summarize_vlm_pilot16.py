"""Aggregate the selected local development pipeline for Pilot-16 or Pilot-30.

Does not reassign run IDs or pretend that the selected comparison subset is an
independent validation set. Scorer-only draft references are opened only after
all applicable subruns have terminated with paired Contract 06 validation.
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


PILOT30_PIPELINE = "single_pass"
ENVIRONMENT_FIELDS = ("python", "platform", "gpu", "gpu_total_mib", "cuda", "device", "dtype",
                      "native_versions", "driver_version")


def load_subrun(root, mode, *, expected_images=8):
    mapping = read_json(root / "run_map.json")
    expected_questions = 3 * expected_images
    check(mapping["execution_mode"] == mode and mapping["image_count"] == expected_images
          and mapping["question_count"] == expected_questions,
          "wrong reduced pilot subrun scope")
    qraw = (root / "execution_questions.ndjson").read_bytes()
    check(sha(qraw) == mapping["execution_questions_sha256"], "subrun question byte pin mismatch")
    questions = index(read_lines(root / "execution_questions.ndjson", e.Question), slot)
    image_counts = Counter(q.image_id for q in questions.values())
    check(len(questions) == expected_questions and len(image_counts) == expected_images and set(image_counts.values()) == {3},
          "unexpected number of images or questions in reduced subrun")
    final, _, runs, invocations = collect_runs(root, set(questions))
    return mapping, questions, final, runs, invocations


def merge_distinct(a, b, message):
    check(not (a.keys() & b.keys()), message)
    return {**a, **b}


def draft_annotations(pilot, questions):
    qfile, afile = pilot / "questions.ndjson", pilot / "scorer_draft/annotations.ndjson"
    check(sha(qfile.read_bytes()) == QUESTIONS_PIN and sha(afile.read_bytes()) == ANNOTATION_PIN,
          "original scorer draft byte pin mismatch")
    original_q = index(read_lines(qfile, e.Question), slot)
    original_a = index(read_lines(afile, e.Annotation), slot)
    check(len(original_q) == len(original_a) == 120 and set(original_q) == set(original_a)
          and all(original_q.get(key) == q for key, q in questions.items()),
          "aggregate question projection differs from pinned originals")
    return {key: original_a[key] for key in questions}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison-root", type=Path, required=True)
    p.add_argument("--continuation-root", type=Path, required=True)
    p.add_argument("--extension-root", type=Path, help="completed 14-image Pilot-30 extension")
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, help="new private directory for the aggregate")
    args = p.parse_args()
    comp, cont, pilot = (x.resolve(strict=True) for x in (args.comparison_root, args.continuation_root, args.pilot_root))
    output = args.output_dir.resolve() if args.output_dir is not None else None
    if args.extension_root is not None:
        ext = args.extension_root.resolve(strict=True)
        return summarize_pilot30(comp, cont, ext, pilot, output or ext / "pilot30_aggregate")
    output = output or cont / "pilot16_aggregate"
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
    annotations = draft_annotations(pilot, questions)
    # Same device/config; retain distinct cold starts and runtime base source pins.
    ce, te = read_json(comp / "environment.json"), read_json(cont / "environment.json")
    for key in ENVIRONMENT_FIELDS:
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


def _read_pinned(root, filename, expected):
    raw = (root / filename).read_bytes()
    check(sha(raw) == expected, f"byte pin mismatch: {filename}")
    return c.decode_json(raw)


def _combine_pilot30(runs, questions):
    combined, invocations = {}, {}
    for variant in ("A", "B"):
        key = PILOT30_PIPELINE, variant
        traces, attempts, branch_invocations = {}, {}, {}
        for run in runs:
            traces = merge_distinct(traces, run[key]["traces"], "overlapping response slot")
            attempts = merge_distinct(attempts, run[key]["q_attempts"], "overlapping attempt slot")
            branch_invocations = merge_distinct(branch_invocations, run[key]["invocations"], "duplicate invocation ref")
        check(traces.keys() == attempts.keys() == questions.keys(),
              "incomplete cohort when joining selected conditions")
        combined[key] = {"traces": traces, "q_attempts": attempts, "invocations": branch_invocations}
        invocations = merge_distinct(invocations, branch_invocations, "duplicate invocation across branches")
    all_ids = [trace.response_id for run in combined.values() for trace in run["traces"].values()]
    check(len(all_ids) == len(set(all_ids)), "response ID reused across selected runs")
    return combined, invocations


def _report_scope(runs, questions, annotations, rows):
    conditions, invocations = _combine_pilot30(runs, questions)
    pair_rows = [row for row in rows if row["pipeline"] == PILOT30_PIPELINE]
    check(index(pair_rows, lambda row: (row["image_id"], row["question_id"])).keys() == questions.keys(),
          "missing/extra paired-input slots")
    paired = pair_summary(PILOT30_PIPELINE, conditions, pair_rows, questions.keys())
    check(paired["actual_common_input_mismatches"] == 0, "A/B common input digest mismatch")
    return {
        "image_count": len({question.image_id for question in questions.values()}),
        "question_count": len(questions),
        "question_traces": 2 * len(questions),
        "model_invocations": len(invocations),
        "conditions": {
            key[1]: summarize_condition(key, condition, questions, annotations, invocations, {})
            for key, condition in conditions.items()
        },
        "paired_inputs": paired,
    }


def summarize_pilot30(comp, cont, ext, pilot, output):
    check(not output.exists() and not any(output.is_relative_to(root) for root in (ROOT, pilot, comp, cont)),
          "output must be a new private results directory")
    configurations = ((comp, "comparison", 8), (cont, "selected-continuation", 8), (ext, "pilot30-extension", 14))
    roots = (comp, cont, ext)
    loaded = [load_subrun(root, mode, expected_images=count) for root, mode, count in configurations]
    cm, cq, cf, cr, _ = loaded[0]
    tm, tq, tf, tr, _ = loaded[1]
    em, eq, ef, er, _ = loaded[2]
    plan = _read_pinned(ext, "pilot30_plan.json", em["pilot30_plan_sha256"])
    check(plan["phase"] == "pilot" and plan["revision"] == "pilot30-local-extension-v1"
          and plan["formal_enabled"] is False and plan["comparison_group"] == comp.name
          and plan["pilot16_continuation_group"] == cont.name, "unexpected Pilot-30 plan or baseline")
    baseline = _read_pinned(cont, "pilot16_aggregate/pilot16_metrics.json", plan["pilot16_metrics_sha256"])
    _read_pinned(cont, "run_map.json", plan["pilot16_run_map_sha256"])
    _read_pinned(cont, "final_status.json", plan["pilot16_completion_sha256"])
    _read_pinned(cont, "pilot16_plan.json", plan["pilot16_plan_sha256"])
    check(baseline["selected_pipeline"] == tm["selected_pipeline"] == em["selected_pipeline"] == PILOT30_PIPELINE
          and tm["pipelines"] == em["pipelines"] == [PILOT30_PIPELINE]
          and baseline["image_count"] == 16 and baseline["question_count"] == 48,
          "Pilot-30 must extend the same completed Single-pass aggregate")
    for key in ("base_config_sha256", "profile_config_sha256", "original_pending_manifest_sha256"):
        check(cm[key] == tm[key] == em[key] == plan[key], f"incompatible source run pin: {key}")
    check(tm["comparison_selection_sha256"] == em["comparison_selection_sha256"]
          and sha((comp / "technical_selection.json").read_bytes()) == em["comparison_selection_sha256"],
          "run selection decision differs")

    def hashes_for(root, conditions):
        return {
            root.name + "/" + path.relative_to(root).as_posix(): sha(path.read_bytes())
            for variant in ("A", "B") for path in conditions[PILOT30_PIPELINE, variant]["folder"].glob("*.ndjson")
        }

    selected_refs = [
        [row["run_id"] for row in mapping["runs"] if row["pipeline"] == PILOT30_PIPELINE]
        for mapping in (cm, tm, em)
    ]
    old_hashes = hashes_for(comp, cr) | hashes_for(cont, tr)
    check(baseline["artifact_hashes"] == old_hashes
          and baseline["subrun_eval_refs"] == dict(zip(("comparison", "continuation"), selected_refs[:2], strict=True)),
          "Pilot-16 original logs or run IDs have changed")
    comp_ids, cont_ids, ext_ids = ({slot_id[0] for slot_id in qs} for qs in (cq, tq, eq))
    check(baseline["subrun_image_ids"] == {"comparison": sorted(comp_ids), "continuation": sorted(cont_ids)}
          and ext_ids == set(plan["extension_image_ids"]) and not comp_ids & cont_ids
          and not ((comp_ids | cont_ids) & ext_ids), "image overlap or deviation from sealed selection")
    image_ids = comp_ids | cont_ids | ext_ids
    check(Counter(image_id[4] for image_id in image_ids) == {"I": 20, "O": 5, "N": 5}
          and Counter(int(image_id[5:]) // 3 for image_id in image_ids if image_id[4] == "I")
          == dict.fromkeys(range(10), 2), "Pilot-30 composition must be 20/5/5 with two images per group")
    questions = merge_distinct(merge_distinct(cq, tq, "overlapping baseline slots"), eq, "overlapping extension slots")
    check(len(questions) == len({q.sample_id for q in questions.values()}) == 90, "expected 90 unique pilot questions")
    digests = set()
    for root, mapping, expected_images in zip(roots, (cm, tm, em), (comp_ids, cont_ids, ext_ids), strict=True):
        raw = (root / "pilot_images_local_scope.ndjson").read_bytes()
        check(sha(raw) == mapping["local_execution_manifest_sha256"], "run image manifest byte pin mismatch")
        manifest = index((e.decode_evidence_record(line) for line in raw.splitlines()), lambda row: row.image_id)
        check(manifest.keys() == expected_images, "run image scope mismatch")
        check(all(type(row) is e.PilotImage and row.audit_status is e.AuditStatus.APPROVED for row in manifest.values()),
              "run manifest contains an unaudited image")
        digests.update(row.image_digest for row in manifest.values())
    check(len(digests) == 30, "duplicate image digest in Pilot-30")
    environments = [read_json(root / "environment.json") for root in roots]
    for key in ENVIRONMENT_FIELDS:
        check(environments[0][key] == environments[1][key] == environments[2][key],
              f"non-comparable pilot runtime: {key}")

    # Open the draft scorer store only after all three groups have completed.
    annotations = draft_annotations(pilot, questions)

    paired_rows = [read_lines(root / "paired_inputs.ndjson") for root in roots]
    extension = _report_scope((er,), eq, annotations, paired_rows[2])
    overall_rows = [row for rows in paired_rows for row in rows]
    overall = _report_scope((cr, tr, er), questions, annotations, overall_rows)
    report = {
        "state": "COMPLETED_DEVELOPMENT_AGGREGATE",
        "scope": "Pilot-30 development with Pilot-16 selection-set reuse",
        "selected_pipeline": PILOT30_PIPELINE, "reviewer_labels": "not_run",
        "plan_sha256": em["pilot30_plan_sha256"], "profile_config_sha256": em["profile_config_sha256"],
        "pilot16_metrics_sha256": plan["pilot16_metrics_sha256"], "draft_annotations_sha256": ANNOTATION_PIN,
        "subrun_groups": [root.name for root in roots],
        "subrun_eval_refs": selected_refs,
        "paired_contract_validation": [status["paired_contract_validation"] for status in (cf, tf, ef)],
        "artifact_hashes": old_hashes | hashes_for(ext, er),
        "elapsed_seconds_extension": ef["elapsed_seconds"],
        "extension_14": extension, "overall_30": overall,
    }
    output.mkdir(exist_ok=False)
    (output / "pilot30_metrics.json").write_bytes(json_bytes(report))
    with (output / "pilot30_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("scope", "variant", "metric", "numerator", "denominator", "value_percent"))
        for scope, result in (("extension_14", extension), ("overall_30", overall)):
            for variant, metrics in result["conditions"].items():
                for name, value in metrics.items():
                    if type(value) is dict and set(value) == {"numerator", "denominator", "value"}:
                        writer.writerow((scope, variant, name, value["numerator"], value["denominator"], value["value"]))
    print("PILOT30 AGGREGATE", output, flush=True)
    for scope, result in (("extension_14", extension), ("overall_30", overall)):
        for variant, metrics in result["conditions"].items():
            print(scope, variant, "valid", metrics["validated_vqa_result_rate"],
                  "draft attributes", metrics["draft_attribute_match_rate"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
