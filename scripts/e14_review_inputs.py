"""File-level review inputs for E14. Field values reflect decisions made under the approved rubric."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import NAMESPACE_OID, uuid5

from src.vlm import contracts as c, evidence as e

from scripts.review_vlm_assistant import AgreementWeights, ReviewBatch, ReviewGrade


def _sequence(value):
    return type(value) in (list, tuple)


def _attribute_ids(value):
    return (_sequence(value) and all(type(item) is str and item in c.ATTRIBUTE_VOCABULARY_V1 for item in value)
            and len(set(value)) == len(value))


def _nonnegative_int(value):
    return type(value) is int and value >= 0


def _claims(value):
    return _sequence(value) and len(value) == 2 and all(_nonnegative_int(n) for n in value) and value[0] <= value[1]


_FIELD_CHECKS = {
    "vqa_correct": lambda value: type(value) is bool,
    "correct_attributes": lambda value: value is None or _attribute_ids(value),
    "hallucination": lambda value: value is None or type(value) is bool,
    "claims": lambda value: value is None or _claims(value),
    "correct_citations": lambda value: value is None or _nonnegative_int(value),
    "vietnamese_level": lambda value: value is None or type(value) is str and bool(value.strip()),
}


@dataclass(frozen=True, slots=True)
class ReviewPlan:
    rubric: e.ReviewRubric
    shuffle_seed: int
    image_refs: Mapping[str, str]
    agreement_weights: Mapping[str, AgreementWeights]


def read_review_plan(raw: bytes, manifest: e.ApprovedManifest, rubric_version: str) -> ReviewPlan:
    plan = c.decode_json(raw)
    expected = {"rubric_version", "reviewer_ids", "adjudicator_id", "shuffle_seed",
                "fields", "review_image_refs", "agreement_weights"}
    c._require(type(plan) is dict and plan.keys() == expected, "invalid E14 review plan fields")
    c._require(plan["rubric_version"] == rubric_version and type(plan["shuffle_seed"]) is int,
               "review plan does not match the locked rubric or shuffle seed")
    fields, refs, weights = (plan[name] for name in ("fields", "review_image_refs", "agreement_weights"))
    c._require(type(fields) is list and all(type(field) is str and field in _FIELD_CHECKS for field in fields)
               and len(fields) == len(set(fields)) and "vqa_correct" in fields, "review plan must include vqa_correct")
    c._require(type(refs) is dict and refs.keys() <= manifest.images.keys()
               and all(type(ref) is str and ref.strip() for ref in refs.values()), "invalid approved reviewer image refs")
    c._require(type(weights) is dict and weights.keys() <= set(fields), "agreement weights outside the selected fields")
    matrices = {}
    for field, matrix in weights.items():
        c._require(type(matrix) is dict and matrix.keys() == {"levels", "weights"}
                   and type(matrix["levels"]) is list and type(matrix["weights"]) is list
                   and all(type(row) is list for row in matrix["weights"]), "invalid weighted agreement matrix")
        matrices[field] = AgreementWeights(tuple(matrix["levels"]), tuple(tuple(row) for row in matrix["weights"]))
    c._require(type(plan["reviewer_ids"]) is list, "reviewer_ids must be an array")
    rubric = e.ReviewRubric(rubric_version=rubric_version, field_checks={key: _FIELD_CHECKS[key] for key in fields},
                            reviewer_ids=tuple(plan["reviewer_ids"]), adjudicator_id=plan["adjudicator_id"])
    return ReviewPlan(rubric, plan["shuffle_seed"], refs, matrices)


def grade_review(labels, _annotation, _content) -> ReviewGrade:
    attributes = labels.get("correct_attributes")
    claims = labels.get("claims")
    return ReviewGrade(vqa_correct=labels["vqa_correct"], correct_attributes=None if attributes is None else tuple(attributes),
                       hallucination=labels.get("hallucination"), claims=None if claims is None else tuple(claims),
                       correct_citations=labels.get("correct_citations"), vietnamese_level=labels.get("vietnamese_level"))


def reviewer_template(batch: ReviewBatch, rubric: e.ReviewRubric, reviewer_id: str) -> tuple[dict, ...]:
    c._require(reviewer_id in rubric.reviewer_ids, "reviewer is outside the locked rubric")
    return tuple({
        "record_type": "reviewer_label", "schema_version": "1.0",
        "reviewer_label_id": uuid5(NAMESPACE_OID, reviewer_id + "\0" + packet.response_id).hex,
        "response_id": packet.response_id, "reviewer_id": reviewer_id, "rubric_version": rubric.rubric_version,
        "labels": dict.fromkeys(rubric.field_checks), "submitted_at": None,
    } for packet in batch.blinded)


def adjudication_template(response_ids, labels, rubric: e.ReviewRubric) -> tuple[dict, ...]:
    refs = {(row.response_id, row.reviewer_id): row.reviewer_label_id for row in labels}
    return tuple({
        "record_type": "adjudicated_label", "schema_version": "1.0", "response_id": response_id,
        "rubric_version": rubric.rubric_version,
        "reviewer_label_refs": [refs[response_id, reviewer] for reviewer in rubric.reviewer_ids],
        "final_labels": dict.fromkeys(rubric.field_checks), "resolved_by": rubric.adjudicator_id,
        "resolution_note": None,
    } for response_id in response_ids)
