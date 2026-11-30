"""Post-run pilot-only technical summary and draft scorer diagnostics.

This separately opened scorer runs only after the evaluator has stopped. It
never imports/executes Qwen or sends references back to the assistant. Draft
annotation agreement is not independent human VQA accuracy, groundedness,
hallucination rate, citation correctness, or a formal deployment decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm import contracts as c, evidence as e  # noqa: E402


ANNOTATION_PIN = "54f8fbf6130a359696cc3822a9ec69f27a065826441aaf938dbeaaadbb8ca1a4"
QUESTIONS_PIN = "c281fbcb8cdef4913f053b05f9385f16ad22e288369c5c93e9615b41efebf639"
EXPECTED_Q = 120
COMPLETE_ATTRS = set(c.ATTRIBUTE_VOCABULARY_V1)


def sha(raw):
    return sha256(raw).hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def obj(record):
    return c.decode_json(c.encode_record(record))


def read_json(path):
    return c.decode_json(path.read_bytes())


def read_lines(path, cls=None):
    raw = path.read_bytes()
    rows = [c.decode_json(line) if cls is None else e.decode_evidence_record(line) for line in raw.splitlines()]
    check(cls is None or all(type(row) is cls for row in rows), f"wrong record class: {path.name}")
    return rows


def index(rows, key):
    result = {}
    for item in rows:
        k = key(item)
        check(k not in result, "duplicate row key")
        result[k] = item
    return result


def slot(row):
    return row.image_id, row.question_id


def pct(num, den):
    return {"numerator": num, "denominator": den, "value": 100.0 * num / den if den else None}


def distribution(values):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    def percentile(p):
        pos = (len(vals) - 1) * p
        lo = int(pos)
        return vals[lo] + (pos - lo) * (vals[min(lo + 1, len(vals) - 1)] - vals[lo])
    return {"n": len(vals), "mean": sum(vals) / len(vals), "p50": percentile(.5), "p95": percentile(.95),
            "min": vals[0], "max": vals[-1]}


def schema_diagnostics(invocation):
    """Flag observed schema problems; never repair or reinterpret raw output."""
    if invocation.parse_status is e.ParseStatus.INVALID_JSON:
        return ("invalid_json",)
    if invocation.schema_validation_status is not e.SchemaValidationStatus.INVALID:
        return ()
    try:
        data = c.decode_json(invocation.raw_output.encode("utf-8"))
    except c.ContractError:
        return ("invalid_json",)
    if type(data) is not dict:
        return ("non_object_root",)
    flags = set()
    required = {"attributes", "answer_vi", "disposition", "uncertainty", "abstention_reason", "source_ids"}
    if set(data) != required:
        flags.add("missing_or_extra_output_keys")
    disposition = data.get("disposition")
    legal = {x.value for x in c.Disposition}
    if type(disposition) is not str or disposition not in legal:
        flags.add("invalid_disposition_enum")
    if (disposition == "not_applicable") != (invocation.stage_type is c.Operation.ATTRIBUTES):
        flags.add("disposition_operation_mismatch")
    if type(data.get("uncertainty")) is not str or data["uncertainty"] not in {x.value for x in c.Uncertainty}:
        flags.add("invalid_uncertainty_enum")
    attributes = data.get("attributes")
    if type(attributes) is not list:
        flags.add("attributes_not_array")
    else:
        seen = set()
        for a in attributes:
            if type(a) is not dict:
                flags.add("invalid_attribute_object")
                continue
            field = a.get("attribute_id")
            if type(field) is not str or field not in COMPLETE_ATTRS:
                flags.add("unknown_attribute_id")
            elif field in seen:
                flags.add("duplicate_attribute_id")
            if type(field) is str:
                seen.add(field)
            if field == "coat_color" and a.get("visibility") == "observed":
                val = a.get("value")
                if type(val) is not list:
                    flags.add("observed_coat_color_not_array")
                elif not val or val != [color for color in c.ATTRIBUTE_VOCABULARY_V1[field] if color in val]:
                    flags.add("coat_color_palette_order_or_value")
            try:
                c.decode_record(json_bytes(a), c.AttributeObservation)
            except c.ContractError:
                flags.add("attribute_schema_violation")
    try:
        c.decode_record(invocation.raw_output.encode("utf-8"), c.GeneratedContent)
    except c.ContractError:
        flags.add("generated_content_contract_violation")
    return tuple(sorted(flags or {"other_schema_or_policy_violation"}))


def collect_runs(run_root, planned_slots, *, require_completed=True):
    final = read_json(run_root / "final_status.json")
    mapping = read_json(run_root / "run_map.json")
    check(mapping["phase"] == "pilot" and mapping["formal_enabled"] is False and mapping["scorer_records_loaded"] is False,
          "not an isolated local pilot")
    check(final["state"] == "COMPLETED" if require_completed else final["state"] in ("COMPLETED", "ABORTED", "FAILED"),
          "pilot evaluator not completed")
    if require_completed:
        check(all(item["status"] == "PASS" and item["completed_cohort"] for item in final["paired_contract_validation"].values()),
              "paired contract stage/trace joins not verified")
    pipelines = tuple(mapping["pipelines"])
    check(bool(pipelines) and len(set(pipelines)) == len(pipelines) and set(pipelines) <= {"single_pass", "multi_pass"},
          "unknown active pilot pipelines")
    expected_keys = {(pipeline, variant) for pipeline in pipelines for variant in ("A", "B")}
    runs = {}
    global_invocations = {}
    response_ids = set()
    for item in mapping["runs"]:
        key = item["pipeline"], item["variant"]
        check(key in expected_keys and key not in runs,
              "unexpected duplicate run condition")
        folder = (run_root / item["directory"]).resolve(strict=True)
        check(folder.is_relative_to(run_root), "run directory outside local output")
        provenance = e.decode_evidence_record((folder / "run_provenance.json").read_bytes())
        check(type(provenance) is e.RunProvenance and provenance.phase is e.RunPhase.PILOT
              and provenance.eval_ref.run_id == item["run_id"] and provenance.lock_ref is None, "invalid run provenance")
        traces = index(read_lines(folder / "vqa_traces.ndjson", e.VqaOutputTrace), slot)
        check(set(traces) <= planned_slots and (not require_completed or set(traces) == planned_slots), "trace cohort mismatch")
        attempts = read_lines(folder / "attempts.ndjson")
        q_attempts = index((row for row in attempts if row["question_id"] is not None), lambda r: (r["image_id"], r["question_id"]))
        check(set(traces) <= set(q_attempts) and (not require_completed or set(q_attempts) == set(traces)), "attempt/trace alignment mismatch")
        invocations = index(read_lines(folder / "invocations.ndjson", e.E14ModelInvocation), lambda r:r.ref)
        check(not (global_invocations.keys() & invocations.keys()), "duplicate invocation in run group")
        global_invocations.update(invocations)
        captures = index(read_lines(folder / "capture_metadata.ndjson"), lambda r: r["invocation_id"])
        check(set(captures) == {inv.invocation_id for inv in invocations.values()}, "capture metadata/invocation mismatch")
        for trace in traces.values():
            check(trace.eval_ref == provenance.eval_ref and trace.response_id not in response_ids, "trace identity mismatch")
            response_ids.add(trace.response_id)
        runs[key] = {"provenance": provenance, "traces": traces, "attempts": attempts, "q_attempts": q_attempts,
                      "invocations": invocations, "captures": captures, "folder": folder}
    check(set(runs) == expected_keys, "expected all planned pipeline/variant conditions")
    for data in runs.values():
        for trace in data["traces"].values():
            check(all(ref in global_invocations for ref in trace.invocation_refs), "trace contains missing stage invocation")
    return final, mapping, runs, global_invocations


def observations_for(trace, invocations, pipeline):
    if trace is None:
        return ()
    if pipeline == "single_pass":
        return () if trace.validated_model_output is None else trace.validated_model_output.generated.attributes
    for ref in trace.invocation_refs:
        stage = invocations[ref]
        if stage.stage_type is c.Operation.ATTRIBUTES and stage.terminal_outcome is c.BranchOutcome.OK:
            return stage.validated_stage_output
    return ()


def summarize_condition(key, run, questions, annotations, invocations, extraction_attempts):
    pipeline, variant = key
    traces, attempts = run["traces"], run["q_attempts"]
    out = Counter()
    errors = Counter()
    retrieval = Counter()
    diag = Counter()
    categories = defaultdict(Counter)
    attr_vis = defaultdict(Counter)
    total_fresh, total_amortized = [], []
    source_required = 0
    source_used = 0
    expected_citation_overlap = 0
    for slot_id, question in questions.items():
        ann = annotations[slot_id]
        cat = categories[question.category.value]
        cat["n"] += 1
        cat["expected_abstention" if ann.answerability is e.Answerability.ABSTENTION_EXPECTED else "expected_answer"] += 1
        out["planned"] += 1
        row = attempts.get(slot_id)
        trace = traces.get(slot_id)
        if trace is not None:
            out["traces"] += 1
            retrieval[trace.retrieval_status.value] += 1
        if row is not None:
            out["answer_model_invoked"] += bool(row["model_invoked"])
            out["parse_ok"] += row["parse_status"] == "ok"
            out["schema_valid"] += row["schema_validation_status"] == "valid"
            cat["parse_ok"] += row["parse_status"] == "ok"
            cat["schema_valid"] += row["schema_validation_status"] == "valid"
            if row["stage"] == "blocked_by_extraction":
                out["blocked_by_extraction"] += 1
            if row["reason_code"]:
                errors[row["reason_code"]] += 1
        if trace is not None and trace.policy_blocked:
            out["policy_blocked"] += 1
        generated = None if trace is None or trace.validated_model_output is None else trace.validated_model_output.generated
        if generated is not None:
            out["valid_result"] += 1
            cat["valid_result"] += 1
            out[generated.disposition.value] += 1
            cat[generated.disposition.value] += 1
            if ann.answerability is e.Answerability.ABSTENTION_EXPECTED:
                out["expected_abstention_valid"] += generated.disposition is c.Disposition.ABSTAINED
                cat["expected_abstention_valid"] += generated.disposition is c.Disposition.ABSTAINED
            elif generated.disposition is c.Disposition.ABSTAINED:
                out["wrong_abstain_proxy"] += 1
                cat["wrong_abstain_proxy"] += 1
            else:
                out["answerable_answered"] += 1
            if row is not None and row["total_latency_ms"] is not None:
                latency = row["total_latency_ms"]
                if pipeline == "multi_pass":
                    ex = extraction_attempts[slot_id[0]]
                    latency_ex = ex["total_latency_ms"]
                    if latency_ex is not None:
                        total_fresh.append(latency + latency_ex)
                        total_amortized.append(latency + latency_ex / 3.0)
                else:
                    total_fresh.append(latency)
                    total_amortized.append(latency)
        else:
            out["invalid_or_missing"] += 1
            cat["invalid_or_missing"] += 1
        attrs = {item.attribute_id: item for item in observations_for(trace, invocations, pipeline)}
        out["complete_8_attributes"] += set(attrs) == COMPLETE_ATTRS
        cat["complete_8_attributes"] += set(attrs) == COMPLETE_ATTRS
        for target in ann.target_attributes:
            out["target_attributes"] += 1
            cat["target_attributes"] += 1
            actual = attrs.get(target.attribute_id)
            correct = actual == target
            out["draft_attribute_match"] += correct
            cat["draft_attribute_match"] += correct
            attr_vis[target.visibility.value]["target"] += 1
            attr_vis[target.visibility.value]["matched"] += correct
        if variant == "B" and ann.source_required:
            source_required += 1
            if generated is not None and generated.source_ids:
                source_used += 1
                if ann.expected_source_ids is not c.MISSING and set(generated.source_ids) & set(ann.expected_source_ids):
                    expected_citation_overlap += 1
    # Stage-local errors only; shared extraction errors are reported separately.
    for stage in run["invocations"].values():
        if stage.stage_type is not c.Operation.ATTRIBUTES:
            diag.update(schema_diagnostics(stage))
    answer_rows = list(attempts.values())
    expected_abstentions = sum(a.answerability is e.Answerability.ABSTENTION_EXPECTED for a in annotations.values())
    answerable = len(annotations) - expected_abstentions
    metrics = {"planned_question_slots": len(questions), "trace_coverage": pct(out["traces"], len(questions)),
        "answer_invocation_rate": pct(out["answer_model_invoked"], len(questions)), "json_parse_rate": pct(out["parse_ok"], len(questions)),
        "schema_valid_rate": pct(out["schema_valid"], len(questions)), "validated_vqa_result_rate": pct(out["valid_result"], len(questions)),
        "failure_rate": pct(out["invalid_or_missing"], len(questions)), "complete_8_attribute_slot_rate": pct(out["complete_8_attributes"], len(questions)),
        "draft_attribute_match_rate": pct(out["draft_attribute_match"], out["target_attributes"]),
        "draft_abstention_disposition_match_rate": pct(out["expected_abstention_valid"], expected_abstentions),
        "draft_unnecessary_abstention_rate": pct(out["wrong_abstain_proxy"], answerable),
        "draft_answerable_answered_rate": pct(out["answerable_answered"], answerable),
        "raw_counts": dict(out), "reason_counts": dict(errors), "retrieval_status_counts": dict(retrieval),
        "schema_error_diagnostics_nonexclusive": dict(diag), "category_counts": {k: dict(v) for k,v in cats_sorted(categories)},
        "draft_attribute_by_visibility": {k: dict(v) for k,v in sorted(attr_vis.items())},
        "kb_citation_coverage_technical": pct(source_used, source_required) if variant == "B" else None,
        "draft_expected_source_overlap": pct(expected_citation_overlap, source_required) if variant == "B" else None,
        "answer_stage_latency_ms_all_measured": distribution(r["total_latency_ms"] for r in answer_rows),
        "answer_stage_generation_ms_all_measured": distribution(r["generation_ms"] for r in answer_rows),
        "answer_stage_retrieval_bind_ms": distribution(r["bind_ms"] for r in answer_rows),
        "successful_full_request_latency_ms_new_image": distribution(total_fresh),
        "successful_full_request_latency_ms_amortized_3_questions": distribution(total_amortized),
        "input_tokens": distribution(r["input_tokens"] for r in answer_rows), "output_tokens": distribution(r["output_tokens"] for r in answer_rows),
        "kb_tokens": distribution(r["kb_tokens"] for r in answer_rows),
        "peak_vram_allocated_mib": distribution(r["peak_vram_allocated_mib"] for r in answer_rows),
        "peak_vram_reserved_mib": distribution(r["peak_vram_reserved_mib"] for r in answer_rows),
        "rss_mib": distribution(r["rss_mib"] for r in answer_rows),
        "semantic_metrics_not_scored": ["VQA accuracy", "hallucination rate", "groundedness", "citation correctness", "independent agreement"]}
    return metrics


def cats_sorted(categories):
    return sorted(categories.items())


def extraction_summary(run, planned_images):
    rows = [r for r in run["attempts"] if r["operation"] == "attributes"]
    flags = Counter()
    for stage in run["invocations"].values():
        if stage.stage_type is c.Operation.ATTRIBUTES:
            flags.update(schema_diagnostics(stage))
    return {"planned_images": planned_images, "attempted": len(rows), "model_invocations": sum(r["model_invoked"] for r in rows),
        "valid_extraction": pct(sum(r["outcome"] == "ok" for r in rows), planned_images),
        "complete_8_extraction": pct(sum(r["outcome"] == "ok" and r["attribute_count"] == 8 for r in rows), planned_images),
        "json_parse_rate": pct(sum(r["parse_status"] == "ok" for r in rows), planned_images),
        "schema_valid_rate": pct(sum(r["schema_validation_status"] == "valid" for r in rows), planned_images),
        "schema_error_diagnostics_nonexclusive": dict(flags),
        "latency_ms": distribution(r["total_latency_ms"] for r in rows),
        "generation_ms": distribution(r["generation_ms"] for r in rows),
        "peak_vram_allocated_mib": distribution(r["peak_vram_allocated_mib"] for r in rows),
        "peak_vram_reserved_mib": distribution(r["peak_vram_reserved_mib"] for r in rows),
        "error_counts": dict(Counter(r["reason_code"] for r in rows if r["reason_code"]))}


def pair_summary(pipeline, runs, pair_rows, slots):
    rows = [r for r in pair_rows if r["pipeline"] == pipeline]
    by_slot = index(rows, lambda row:(row["image_id"], row["question_id"]))
    a, b = (runs[pipeline, v]["traces"] for v in ("A", "B"))
    statuses = Counter()
    raw_same = 0
    empty_both_raw = 0
    for s in slots:
        aa = a.get(s)
        bb = b.get(s)
        av = aa is not None and aa.validated_model_output is not None
        bv = bb is not None and bb.validated_model_output is not None
        statuses["both_valid" if av and bv else "only_A_valid" if av else "only_B_valid" if bv else "neither_valid"] += 1
        data = by_slot.get(s)
        if data and data["verified_pair"] and data["B"]["kb_tokens"] == 0 and aa and bb and aa.raw_model_output is not None and bb.raw_model_output is not None:
            empty_both_raw += 1
            raw_same += aa.raw_model_output == bb.raw_model_output
    return {"planned_pairs": len(slots), "both_prepared": sum(r["verified_pair"] for r in rows),
            "preflight_missing_or_skipped": len(slots) - sum(r["verified_pair"] for r in rows),
            "actual_common_input_mismatches": sum(bool(r["A"] and r["B"] and r["A"]["hash"] != r["B"]["hash"]) for r in rows),
            "valid_output_pair_counts": dict(statuses),
            "raw_output_identity_when_context_empty_and_both_raw_available": pct(raw_same, empty_both_raw)}


def create_draft_packet(output, runs, questions):
    # No reviewer identities, labels or independent decisions are synthesized.
    packets, refs = [], []
    image_aliases = {image_id: sha(("pilot-review-image\0" + image_id).encode())[:20] for image_id, _ in questions}
    for run in runs.values():
        for trace in run["traces"].values():
            question = questions[slot(trace)]
            packet = e.BlindedResponse(response_id=trace.response_id, review_image_ref=image_aliases[trace.image_id],
                question=question.question, content_for_review=None if trace.validated_model_output is None else trace.validated_model_output.generated,
                rubric_version="pilot40-draft-unapproved-v1")
            # The blinded packet lacks run IDs and expected answers. As specified
            # in the protocol, source IDs and output shape can still reveal a condition.
            packets.append(packet)
            refs.append(e.ResponseIndex(response_id=trace.response_id, eval_ref=trace.eval_ref,
                image_id=trace.image_id, question_id=trace.question_id))
    random.Random(20261130).shuffle(packets)
    (output / "draft_blinded_packets.ndjson").write_bytes(b"\n".join(c.encode_record(r) for r in packets) + b"\n")
    (output / "private_response_index.ndjson").write_bytes(b"\n".join(c.encode_record(r) for r in refs) + b"\n")
    (output / "private_review_image_map.json").write_bytes(json_bytes({alias: image_id for image_id, alias in image_aliases.items()}))


def write_report(output, report):
    def f(value):
        return "N/A" if value is None else f"{value:.2f}"
    def rate(metric):
        return f"{metric['numerator']}/{metric['denominator']} ({f(metric['value'])}%)"
    def seconds(stat):
        return "N/A" if stat["p50"] is None else f"{stat['p50']/1000:.2f} / {stat['p95']/1000:.2f} (n={stat['n']})"
    title = "Kết quả Pilot-16" if report["execution_mode"] == "pilot16-two-subruns" else "Kết quả pilot cục bộ"
    lines = ["# Task 08.03 — " + title, "",
        f"Kiểm thử kỹ thuật trên {report['image_count']} ảnh và {report['question_count']} câu hỏi phát triển. "
        f"Đã ghi {report['question_traces']}/{report['planned_question_traces']} bản ghi trả lời và {report['model_invocations']} lượt gọi mô hình.", "",
        f"Mã lượt chạy `{report['run_group']}`. Trạng thái `{report['state']}`.", "",
        "| Điều kiện | Parse OK | Schema valid | Output VQA valid | Đủ 8 thuộc tính | Match target thuộc tính nháp | Latency mới ảnh thành công p50/p95 (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, m in report["conditions"].items():
        lines.append(f"| {key} | {rate(m['json_parse_rate'])} | {rate(m['schema_valid_rate'])} | {rate(m['validated_vqa_result_rate'])} | {rate(m['complete_8_attribute_slot_rate'])} | {rate(m['draft_attribute_match_rate'])} | {seconds(m['successful_full_request_latency_ms_new_image'])} |")
    lines += ["", "## Thời gian và bộ nhớ", "",
        "| Điều kiện | Latency thành công p50/p95 (s), phân bổ chi phí trích xuất nếu có | VRAM cấp phát đỉnh giai đoạn trả lời (MiB) | RSS tiến trình đỉnh quan sát được (MiB) |",
        "| --- | ---: | ---: | ---: |"]
    for key, m in report["conditions"].items():
        lines.append(f"| {key} | {seconds(m['successful_full_request_latency_ms_amortized_3_questions'])} | "
                     f"{f(m['peak_vram_allocated_mib']['max'])} | {f(m['rss_mib']['max'])} |")
    ex = report["shared_extraction"]
    if ex is not None:
        lines += ["", f"Multi-pass trích xuất hợp lệ trên {rate(ex['valid_extraction'])} ảnh và đủ 8 thuộc tính trên {rate(ex['complete_8_extraction'])} ảnh. "
            f"VRAM cấp phát đỉnh ở bước trích xuất là {f(ex['peak_vram_allocated_mib']['max'])} MiB. "
            "Mẫu số của cả hai nhánh bao gồm các câu hỏi bị chặn do lỗi trích xuất."]
    lines += ["", "## Cặp A/B", "", "| Pipeline | Input parity verified | Mismatch | Cả hai valid | Chỉ A valid | Chỉ B valid | Cả hai không valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for pipeline, p in report["pairs"].items():
        counts = p["valid_output_pair_counts"]
        lines.append(f"| {pipeline} | {p['both_prepared']}/{p['planned_pairs']} | {p['actual_common_input_mismatches']} | {counts.get('both_valid',0)} | {counts.get('only_A_valid',0)} | {counts.get('only_B_valid',0)} | {counts.get('neither_valid',0)} |")
    lines += ["", "## Giới hạn diễn giải", "",
        "- Mỗi tỷ lệ đầu ra tính trên toàn bộ câu hỏi đã lên lịch, kể cả lỗi suy luận và lỗi kiểm tra cấu trúc. Bản ghi lưu văn bản mô hình sinh nguyên trạng.",
        f"- Độ khớp thuộc tính và trạng thái trả lời dùng {report['question_count']} chú thích nháp tương ứng với các câu hỏi đã chạy. VQA accuracy, hallucination, groundedness, citation correctness và agreement cần chấm độc lập.",
        "- Độ trùng citation đo sự hiện diện của mã tài liệu tham chiếu. Chấm nội dung cần kiểm tra từng nhận định có căn cứ từ nguồn tương ứng.",
        "- Latency giai đoạn trả lời gồm truy xuất và chạy mô hình. Mốc ảnh mới của Multi-pass cộng thời gian trích xuất cho một câu. Mốc dùng lại thuộc tính phân bổ thời gian trích xuất cho ba câu. Các phân vị dùng nội suy vị trí `(n-1)*p`.",
        "- `draft_blinded_packets.ndjson` hỗ trợ hiệu chỉnh rubric. Mã tài liệu và hình dạng đầu ra có thể giúp người chấm suy ra nhánh.", ""]
    if report["execution_mode"] == "pilot16-two-subruns":
        lines += ["Pilot-16 gồm 8 ảnh dùng để chọn pipeline và 8 ảnh bổ sung. Hai lượt giữ Run ID riêng. Việc tái sử dụng tập chọn làm giới hạn tính độc lập của kết quả tổng hợp. Phạm vi thực nghiệm gồm 10 lớp đại diện cho 10 nhóm hình thái, 3 ảnh chó ngoài phạm vi và 3 ảnh không phải chó.", ""]
    (output / "pilot_technical_report.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    args = parser.parse_args()
    run_root, pilot_root = args.run_root.resolve(strict=True), args.pilot_root.resolve(strict=True)
    output = run_root / "scorer_analysis"
    check(not output.exists(), "refuse to overwrite analysis; preserve previous records")
    # Do not even open scorer-only references while an evaluator is still
    # running or if there is no completed local-pilot evidence.
    final_marker = read_json(run_root / "final_status.json")
    check(final_marker["state"] == "COMPLETED", "scorer is only opened after the local pilot is complete")
    qbytes = (pilot_root / "questions.ndjson").read_bytes()
    abytes = (pilot_root / "scorer_draft/annotations.ndjson").read_bytes()
    check(sha(qbytes) == QUESTIONS_PIN and sha(abytes) == ANNOTATION_PIN, "draft questions/annotations changed")
    all_questions = index([e.decode_evidence_record(line) for line in qbytes.splitlines()], slot)
    all_annotations = index([e.decode_evidence_record(line) for line in abytes.splitlines()], slot)
    check(len(all_questions) == EXPECTED_Q and set(all_questions) == set(all_annotations) and all(type(a) is e.Annotation for a in all_annotations.values()),
          "draft annotation slots do not match exact planned questions")
    run_map = read_json(run_root / "run_map.json")
    execution_qbytes = (run_root / "execution_questions.ndjson").read_bytes()
    check(sha(execution_qbytes) == run_map["execution_questions_sha256"], "execution question pin mismatch")
    questions = index([e.decode_evidence_record(line) for line in execution_qbytes.splitlines()], slot)
    check(len(questions) == run_map["question_count"] and all(all_questions.get(s) == q for s,q in questions.items()),
          "execution questions are not a pinned subset of the original cohort")
    annotations = {s: all_annotations[s] for s in questions}
    final, mapping, runs, invocations = collect_runs(run_root, set(questions))
    multi = runs.get(("multi_pass", "A"))
    ex_attempts = index((row for row in multi["attempts"] if row["operation"] == "attributes"), lambda r:r["image_id"]) if multi else {}
    check(multi is None or len(ex_attempts) == mapping["image_count"], "missing shared extraction attempts")
    conditions = {pipeline + "_" + variant: summarize_condition((pipeline, variant), run, questions, annotations, invocations, ex_attempts)
                  for (pipeline, variant), run in runs.items()}
    pair_data = read_lines(run_root / "paired_inputs.ndjson")
    report = {"run_group": run_root.name, "state": final["state"], "execution_mode": mapping["execution_mode"],
        "image_count": mapping["image_count"], "question_count": mapping["question_count"],
        "profile_config_sha256": mapping["profile_config_sha256"], "original_pending_manifest_sha256": mapping["original_pending_manifest_sha256"],
        "planned_question_traces": final["planned_question_traces"], "question_traces": final["question_traces"],
        "model_invocations": final["model_invocations"], "elapsed_seconds": final["elapsed_seconds"],
        "draft_annotations_sha256": ANNOTATION_PIN, "evaluation_scope": "local_pilot_technical_and_unreviewed_draft_proxies_only",
        "conditions": conditions, "shared_extraction": extraction_summary(multi, mapping["image_count"]) if multi else None,
        "pairs": {p: pair_summary(p, runs, pair_data, set(questions)) for p in mapping["pipelines"]},
        "synthetic_warmup": read_json(run_root / "synthetic_cold_warmup.json"), "environment": read_json(run_root / "environment.json"),
        "paired_contract_validation": final["paired_contract_validation"],
        "fatal_or_other_run_error": final.get("error"), "reviewer_labels": "not_run",
        "artifact_hashes": {p.relative_to(run_root).as_posix(): sha(p.read_bytes()) for r in runs.values() for p in r["folder"].glob("*.ndjson")}}
    output.mkdir(exist_ok=False)
    (output / "pilot_metrics.json").write_bytes(json_bytes(report))
    create_draft_packet(output, runs, questions)
    write_report(output, report)
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("condition", "metric", "numerator", "denominator", "value_percent"))
    for name, metrics in conditions.items():
        for metric, value in metrics.items():
            if type(value) is dict and set(value) == {"numerator", "denominator", "value"}:
                writer.writerow((name, metric, value["numerator"], value["denominator"], value["value"]))
    (output / "pilot_metrics.csv").write_bytes(stream.getvalue().encode("utf-8"))
    print("PILOT ANALYSIS", output, flush=True)
    print(json.dumps({name: {k: metrics[k] for k in ("json_parse_rate", "schema_valid_rate", "validated_vqa_result_rate", "draft_attribute_match_rate")}
                      for name, metrics in conditions.items()}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
