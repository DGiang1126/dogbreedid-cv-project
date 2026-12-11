"""Prepare blinded review and aggregate E14 scores in the approved scorer scope."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random

from src.vlm import contracts as c, evidence as e

from scripts.evaluate_vlm_assistant_formal import ANSWER_STAGE, REVIEW_HASHES_FILE, REVIEW_INPUT_FILES
from scripts.summarize_vlm_pilot import distribution, index, obj, slot


@dataclass(frozen=True, slots=True)
class CompletedReviewSource:
    runs: tuple[e.RunProvenance, e.RunProvenance]
    manifest: e.ApprovedManifest
    traces: tuple[e.VqaOutputTrace, ...]
    invocations: tuple[e.E14ModelInvocation, ...]


@dataclass(frozen=True, slots=True)
class ReviewBatch:
    private_index: tuple[e.ResponseIndex, ...]
    blinded: tuple[e.BlindedResponse, ...]


@dataclass(frozen=True, slots=True)
class ReviewGrade:
    """Approved rubric projection for one validated model response."""

    vqa_correct: bool
    correct_attributes: tuple[str, ...] | None = None
    hallucination: bool | None = None
    claims: tuple[int, int] | None = None  # grounded and total scorable claims
    correct_citations: int | None = None
    vietnamese_level: str | None = None


@dataclass(frozen=True, slots=True)
class AgreementWeights:
    """Ordinal levels and the approved kappa agreement-weight matrix."""

    levels: tuple[str | int, ...]
    weights: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        size = len(self.levels)
        c._require(size >= 2 and all(type(level) in (str, int) for level in self.levels)
                   and len(set(self.levels)) == size,
                   "weighted agreement requires distinct rubric levels")
        c._require(len(self.weights) == size and all(len(row) == size for row in self.weights),
                   "invalid agreement matrix dimensions")
        for i, row in enumerate(self.weights):
            c._require(row[i] == 1 and all(type(value) in (int, float) and 0 <= value <= 1
                                         and value == self.weights[j][i] for j, value in enumerate(row)),
                       "agreement matrix requires symmetric weights in [0, 1] and a unit diagonal")


def _typed_rows(raw: bytes, record_type: type) -> tuple:
    rows = tuple(e.decode_evidence_record(line) for line in raw.splitlines())
    c._require(all(type(row) is record_type for row in rows), "unexpected record type in review evidence")
    return rows


def load_completed_review_source(
    output_root: Path, *, pair: e.E14PairLock, trusted_runs: Mapping[c.EvalRef, e.TrustedRun],
) -> CompletedReviewSource:
    """Read the completed runner journals from the evaluator's private evidence store.

    TrustedRun and E14PairLock come from the approved run scope. The journal
    inventory is written by the runner after stage and input parity validation.
    """
    refs = pair.a, pair.b
    c._require(trusted_runs.keys() == set(refs) and pair.answer_stage is ANSWER_STAGE
               and not pair.shared_extraction, "the approved Single-pass pair is required")
    # Reuse the Contract 06 pair admission checks without replaying model calls.
    starts = tuple(replace(trusted_runs[ref].provenance, execution_status=e.RunExecutionStatus.RUNNING,
                           finished_at=None) for ref in refs)
    c._require(all(run.phase is e.RunPhase.FORMAL for run in starts), "formal E14 scope is required")
    e.validate_e14_evidence((), (), runs=starts, trusted_runs=trusted_runs, captures={}, pair=pair)
    root = Path(output_root).resolve()
    runs, traces, invocations = [], [], []
    for ref in refs:
        folder = (root / ref.experiment_id / ref.run_id).resolve()
        c._require(folder.is_relative_to(root), "run path is outside the approved evidence store")
        run = e.decode_evidence_record((folder / "run_provenance.json").read_bytes())
        c._require(type(run) is e.RunProvenance and run.eval_ref == ref
                   and run.execution_status is e.RunExecutionStatus.COMPLETED,
                   "review requires both completed runs")
        trusted = trusted_runs[ref]
        e.validate_run_provenance(run, trusted=trusted)
        hashes = c.decode_json((folder / REVIEW_HASHES_FILE).read_bytes())
        c._require(type(hashes) is dict and hashes.keys() == set(REVIEW_INPUT_FILES),
                   "unexpected review input inventory")
        raw_traces, raw_calls = (folder.joinpath(name).read_bytes() for name in REVIEW_INPUT_FILES)
        for name, raw in zip(REVIEW_INPUT_FILES, (raw_traces, raw_calls), strict=True):
            c.verify_sha256(raw, hashes[name])
        run_traces = _typed_rows(raw_traces, e.VqaOutputTrace)
        calls = _typed_rows(raw_calls, e.E14ModelInvocation)
        c._require(index(run_traces, slot).keys() == trusted.manifest.questions.keys(),
                   "review traces must contain the entire locked question cohort")
        by_ref = index(calls, lambda row: row.ref)
        used = set()
        for row in (*run_traces, *calls):
            e.validate_evidence_run_binding(row, run=run, trusted=trusted)
        for trace in run_traces:
            c._require(len(trace.invocation_refs) <= 1
                       and (not trace.policy_blocked or not trace.invocation_refs),
                       "Single-pass trace has incompatible invocation links")
            call = e._bind_e14_trace(trace, by_ref)
            if call is not None:
                c._require(call.stage_type is pair.answer_stage and slot(call) == slot(trace) and call.ref not in used,
                           "invocation does not match the locked Single-pass stage")
                used.add(call.ref)
        c._require(used == by_ref.keys(), "review invocation inventory has an unlinked call")
        runs.append(run)
        traces.extend(run_traces)
        invocations.extend(calls)
    index(traces, lambda row: row.response_id)
    return CompletedReviewSource((runs[0], runs[1]), trusted_runs[pair.a].manifest, tuple(traces), tuple(invocations))


def prepare_review_batch(
    source: CompletedReviewSource, *, rubric: e.ReviewRubric,
    review_image_refs: Mapping[str, str], shuffle_seed: int,
) -> ReviewBatch:
    """Use opaque IDs and validated responses to build the reviewer projection."""
    c._require(all(run.rubric_version == rubric.rubric_version for run in source.runs),
               "review rubric must match the approved runs")
    c._require(type(shuffle_seed) is int, "the caller must supply the locked shuffle seed")
    private, blinded = [], []
    for trace in source.traces:
        private.append(e.ResponseIndex(response_id=trace.response_id, eval_ref=trace.eval_ref,
                                       image_id=trace.image_id, question_id=trace.question_id))
        if trace.validated_model_output is not None:
            ref = review_image_refs.get(trace.image_id)
            c._require(ref is not None, "validated answer is missing an approved review image reference")
            blinded.append(e.make_blinded_packet(trace, rubric=rubric, question=source.manifest.questions[slot(trace)],
                                                 review_image_ref=ref))
    blinded.sort(key=lambda row: row.response_id)
    random.Random(shuffle_seed).shuffle(blinded)
    return ReviewBatch(tuple(private), tuple(blinded))


def write_review_batch(batch: ReviewBatch, *, blinded_file: Path, private_index_file: Path) -> None:
    """Write each projection, allowing a retry of an identical batch."""
    blinded_file, private_index_file = Path(blinded_file).resolve(), Path(private_index_file).resolve()
    c._require(blinded_file != private_index_file, "reviewer packet and private index need distinct files")
    payloads = {path: b"".join(c.encode_record(row) + b"\n" for row in rows)
                for path, rows in ((private_index_file, batch.private_index), (blinded_file, batch.blinded))}
    for path, raw in payloads.items():
        c._require(not path.exists() or path.is_file() and path.read_bytes() == raw,
                   f"review destination already contains different data: {path.name}")
    for path, raw in payloads.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(raw)
        except FileExistsError:
            c._require(path.is_file() and path.read_bytes() == raw,
                       f"review destination changed: {path.name}")


def _json_key(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _ratio(numerator: int, denominator: int, *, na_reason: str = "empty denominator") -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "percent": 100 * numerator / denominator if denominator else None,
            "na_reason": None if denominator else na_reason}


def _agreement(
    labels: Iterable[tuple[dict, dict]], field: str, weights: AgreementWeights | None,
) -> dict:
    original_pairs = tuple((left[field], right[field]) for left, right in labels)
    pairs = Counter((_json_key(left), _json_key(right))
                    for left, right in original_pairs if left is not None and right is not None)
    n = sum(pairs.values())
    exact = sum(count for (left, right), count in pairs.items() if left == right)
    result = {"percent_agreement": _ratio(exact, n), "excluded_null_pairs": len(original_pairs) - n,
              "cohen_kappa": None, "weighted": weights is not None, "na_reason": "no comparable labels"}
    if not n:
        return result

    levels = {} if weights is None else {_json_key(level): i for i, level in enumerate(weights.levels)}
    left_totals, right_totals = Counter(), Counter()
    for (left, right), count in pairs.items():
        left_totals[left] += count
        right_totals[right] += count
    c._require(weights is None or (left_totals.keys() | right_totals.keys()) <= levels.keys(),
               "review label outside the approved weighted agreement levels")

    def weight(left: str, right: str) -> float:
        return float(left == right) if weights is None else weights.weights[levels[left]][levels[right]]

    observed = sum(weight(left, right) * count for (left, right), count in pairs.items()) / n
    expected = sum(weight(left, right) * left_count * right_count
                   for left, left_count in left_totals.items() for right, right_count in right_totals.items()) / (n * n)
    if math.isclose(expected, 1.0, rel_tol=0, abs_tol=1e-12):
        result["na_reason"] = "chance agreement is 1"
    else:
        result["cohen_kappa"] = (observed - expected) / (1 - expected)
        result["na_reason"] = None
    return result


def _checked_grade(grade: ReviewGrade, content: c.GeneratedContent, annotation: e.Annotation) -> ReviewGrade:
    c._require(type(grade) is ReviewGrade and type(grade.vqa_correct) is bool
               and (grade.hallucination is None or type(grade.hallucination) is bool),
               "invalid approved rubric projection")
    if grade.correct_attributes is not None:
        expected_attrs = {item.attribute_id for item in annotation.target_attributes}
        actual_attrs = {item.attribute_id for item in content.attributes}
        c._require(type(grade.correct_attributes) is tuple
                   and all(type(value) is str for value in grade.correct_attributes)
                   and len(set(grade.correct_attributes)) == len(grade.correct_attributes)
                   and set(grade.correct_attributes) <= (expected_attrs & actual_attrs),
                   "credited attributes must exist in the locked target and published response")
    if grade.claims is not None:
        c._require(type(grade.claims) is tuple and len(grade.claims) == 2
                   and all(type(count) is int for count in grade.claims)
                   and 0 <= grade.claims[0] <= grade.claims[1], "invalid grounded claim counts")
    c._require(grade.correct_citations is None or type(grade.correct_citations) is int
               and 0 <= grade.correct_citations <= len(content.source_ids), "invalid citation correctness count")
    c._require(grade.vietnamese_level is None or type(grade.vietnamese_level) is str and grade.vietnamese_level.strip(),
               "invalid Vietnamese quality level")
    return grade


def _summarize(
    traces: tuple[e.VqaOutputTrace, ...], *, grades: Mapping[str, ReviewGrade],
    calls: Mapping[e.InvocationRef, e.E14ModelInvocation], annotations: Mapping[tuple[str, str], e.Annotation],
    with_kb: bool, retrieval_required_slots: frozenset[tuple[str, str]] | None,
) -> dict:
    counts, errors, retrieval, language = Counter(), Counter(), Counter(), Counter()
    required_retrieval = Counter()
    latencies = []
    for trace in traces:
        annotation = annotations[slot(trace)]
        counts["attribute_targets"] += len(annotation.target_attributes)
        counts["source_required"] += annotation.source_required
        expects_abstention = annotation.answerability is e.Answerability.ABSTENTION_EXPECTED
        counts["abstention_expected"] += expects_abstention
        counts["policy_blocked"] += trace.policy_blocked
        retrieval[trace.retrieval_status.value] += 1
        if with_kb and retrieval_required_slots is not None and slot(trace) in retrieval_required_slots:
            required_retrieval[trace.retrieval_status.value] += 1
        if trace.reason_code is not c.MISSING:
            errors[trace.reason_code.value] += 1
        if trace.invocation_refs:
            call = calls[trace.invocation_refs[0]]
            counts["invoked"] += 1
            counts["parsed"] += call.parse_status is e.ParseStatus.OK
        if trace.validated_model_output is None:
            continue

        content = trace.validated_model_output.generated
        grade = grades[trace.response_id]
        counts["valid"] += 1
        counts["vqa_correct"] += grade.vqa_correct
        if grade.correct_attributes is None:
            counts["attribute_targets_ungraded"] += len(annotation.target_attributes)
        else:
            counts["attributes_correct"] += len(grade.correct_attributes)
        if content.disposition is c.Disposition.ABSTAINED:
            counts["correct_abstention"] += expects_abstention and grade.vqa_correct
            counts["incorrect_abstention"] += not expects_abstention
        if grade.hallucination is not None:
            counts["claim_scorable"] += 1
            counts["hallucination"] += grade.hallucination
        if grade.claims is not None:
            counts["grounded_claims"] += grade.claims[0]
            counts["claims"] += grade.claims[1]
        if with_kb:
            counts["source_covered"] += annotation.source_required and bool(content.source_ids)
            if grade.correct_citations is not None:
                counts["citations"] += len(content.source_ids)
                counts["citations_correct"] += grade.correct_citations
        if grade.vietnamese_level is not None:
            language[grade.vietnamese_level] += 1
        latencies.append(calls[trace.invocation_refs[0]].latency_ms)

    q = len(traces)
    invalid = errors.get(c.ErrorCode.INVALID_OUTPUT.value, 0)
    failures = q - counts["valid"] - counts["policy_blocked"] - invalid
    attributes = _ratio(counts["attributes_correct"], counts["attribute_targets"])
    if counts["attribute_targets_ungraded"]:
        attributes.update(numerator=None, percent=None, na_reason="some validated outputs lack rubric attribute scores")
    n_required = sum(required_retrieval.values())
    return {
        "planned_questions": q,
        "vqa_accuracy": _ratio(counts["vqa_correct"], q),
        "json_parse_rate": _ratio(counts["parsed"], q),
        "schema_valid_rate": _ratio(counts["valid"], q),
        "attribute_accuracy": attributes,
        "ungraded_attribute_targets": counts["attribute_targets_ungraded"],
        "hallucination_rate": _ratio(counts["hallucination"], counts["claim_scorable"]),
        "hallucination_full_cohort": _ratio(counts["hallucination"], q),
        "claim_scoring_coverage": _ratio(counts["claim_scorable"], q),
        "groundedness": _ratio(counts["grounded_claims"], counts["claims"]),
        "correct_abstention_rate": _ratio(counts["correct_abstention"], counts["abstention_expected"]),
        "incorrect_abstention_rate": _ratio(counts["incorrect_abstention"], q - counts["abstention_expected"]),
        "citation_correctness": _ratio(counts["citations_correct"], counts["citations"],
                                       na_reason="no scorable citations" if with_kb else "E14-A has no KB slot"),
        "kb_citation_coverage": _ratio(counts["source_covered"], counts["source_required"] if with_kb else 0,
                                       na_reason="no source-required questions" if with_kb else "E14-A has no KB slot"),
        "vietnamese_levels": dict(language),
        "vietnamese_scoring_coverage": _ratio(sum(language.values()), q),
        "retrieval_counts": dict(retrieval),
        "retrieval_rates_on_required_slots": {
            status.value: _ratio(required_retrieval[status.value], n_required)
            for status in c.RetrievalStatus
        } if with_kb and retrieval_required_slots is not None else None,
        "policy_blocked": counts["policy_blocked"],
        "model_invocations": counts["invoked"],
        "invalid_output_count": invalid,
        "inference_failure_rate": _ratio(failures, q),
        "error_counts": dict(errors),
        "validated_answer_latency_ms": distribution(latencies),
    }


def score_review(
    source: CompletedReviewSource, batch: ReviewBatch,
    labels: Iterable[e.ReviewerLabel], adjudications: Iterable[e.AdjudicatedLabel], *,
    rubric: e.ReviewRubric, review_image_refs: Mapping[str, str],
    judge: Callable[[Mapping[str, object], e.Annotation, c.GeneratedContent], ReviewGrade],
    agreement_weights: Mapping[str, AgreementWeights] | None = None,
    retrieval_required_slots: frozenset[tuple[str, str]] | None = None,
) -> dict:
    """Join independent original labels and apply the scorer's approved rubric projection."""
    c._require(all(run.rubric_version == rubric.rubric_version for run in source.runs),
               "review rubric must match the approved runs")
    c._require(retrieval_required_slots is None or retrieval_required_slots <= source.manifest.questions.keys(),
               "retrieval metric scope must be a subset of the locked question slots")
    expected_index = {t.response_id: (t.eval_ref, *slot(t)) for t in source.traces}
    private = index(batch.private_index, lambda row: row.response_id)
    c._require({response_id: (row.eval_ref, *slot(row)) for response_id, row in private.items()} == expected_index,
               "private index must cover the original evidence")
    reviewable = tuple(t for t in source.traces if t.validated_model_output is not None)
    labels, adjudications = tuple(labels), tuple(adjudications)
    e.validate_review_joins(
        reviewable, (private[t.response_id] for t in reviewable), batch.blinded, labels, adjudications,
        rubric=rubric, manifest=source.manifest, review_image_refs=review_image_refs,
    )
    by_reviewer = {(row.response_id, row.reviewer_id): obj(row)["labels"] for row in labels}
    finals = {row.response_id: obj(row)["final_labels"] for row in adjudications}
    originals = {t.response_id: tuple(by_reviewer[t.response_id, reviewer] for reviewer in rubric.reviewer_ids)
                 for t in reviewable}
    weights = {} if agreement_weights is None else agreement_weights
    c._require(weights.keys() <= rubric.field_checks.keys() and all(type(w) is AgreementWeights for w in weights.values()),
               "agreement weights must match approved rubric fields")
    agreement = {field: _agreement(originals.values(), field, weights.get(field)) for field in rubric.field_checks}
    disagreements = {response_id for response_id, (left, right) in originals.items() if _json_key(left) != _json_key(right)}
    pending = disagreements - finals.keys()
    result = {"paired_group_id": source.runs[0].paired_group_id, "lock_ref": source.runs[0].lock_ref,
              "manifest_sha256": source.manifest.manifest_sha256, "rubric_version": rubric.rubric_version,
              "agreement_before_adjudication": agreement,
              "reviewed_response_count": len(reviewable), "reviewer_label_count": len(labels),
              "disagreement_count": len(disagreements), "adjudication_count": len(adjudications),
              "pending_response_ids": sorted(pending)}
    if pending:
        return {"status": "AWAITING_ADJUDICATION", **result}

    grades = {}
    for trace in reviewable:
        response_id = trace.response_id
        annotation = source.manifest.annotations[slot(trace)]
        content = trace.validated_model_output.generated
        labels_for_score = finals.get(response_id, originals[response_id][0])
        grades[response_id] = _checked_grade(judge(labels_for_score, annotation, content), content, annotation)

    calls = index(source.invocations, lambda row: row.ref)
    branches = {}
    for run in source.runs:
        traces = tuple(t for t in source.traces if t.eval_ref == run.eval_ref)
        categories = sorted({source.manifest.questions[slot(t)].category.value for t in traces})
        measure = dict(grades=grades, calls=calls, annotations=source.manifest.annotations,
                       with_kb=run.eval_ref.experiment_id == "E14-B", retrieval_required_slots=retrieval_required_slots)
        branches[run.eval_ref.experiment_id] = {
            "run_id": run.eval_ref.run_id,
            "cohort": _summarize(traces, **measure),
            "by_question_category": {
                category: _summarize(tuple(t for t in traces if source.manifest.questions[slot(t)].category.value == category),
                                     **measure)
                for category in categories
            },
        }

    correctness = {(t.eval_ref.experiment_id, slot(t)): t.response_id in grades and grades[t.response_id].vqa_correct
                   for t in source.traces}
    paired = Counter((correctness["E14-A", key], correctness["E14-B", key]) for key in source.manifest.questions)
    q = len(source.manifest.questions)
    a_only, b_only = paired[True, False], paired[False, True]
    return {"status": "SCORED", **result, "branches": branches,
            "paired_vqa": {"question_pairs": q, "a_only_correct": a_only, "b_only_correct": b_only,
                           "both_correct": paired[True, True], "neither_correct": paired[False, False],
                           "difference_percentage_points_b_minus_a": 100 * (b_only - a_only) / q}}
