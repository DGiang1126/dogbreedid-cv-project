"""Report-only diagnostics: no model execution or real evaluation records."""
from types import SimpleNamespace
import json

import pytest

from src.vlm import contracts as c, evidence as e
from scripts.summarize_vlm_pilot import distribution, schema_diagnostics, summarize_condition


def mock_inv(raw, stage=c.Operation.ATTRIBUTES, *, parse=e.ParseStatus.OK, schema=e.SchemaValidationStatus.INVALID):
    return SimpleNamespace(raw_output=raw, stage_type=stage, parse_status=parse, schema_validation_status=schema)


def test_latency_distribution_interpolation_and_empty_denominator():
    assert distribution([1, 2, 3, 4, None])["p50"] == 2.5
    assert distribution([1, 2, 3, 4])["p95"] == pytest.approx(3.85)
    assert distribution([]) == {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}


def test_independent_schema_diagnostics_do_not_repair_raw():
    raw = json.dumps({"attributes": [{"attribute_id": "coat_color", "visibility": "observed", "value": "black, white"}],
                      "answer_vi": None, "disposition": "observed", "uncertainty": "low",
                      "abstention_reason": None, "source_ids": []})
    invocation = mock_inv(raw)
    flags = schema_diagnostics(invocation)
    assert "observed_coat_color_not_array" in flags
    assert "invalid_disposition_enum" in flags
    assert "disposition_operation_mismatch" in flags
    assert invocation.raw_output == raw


def test_invalid_json_is_not_salvaged():
    raw = '```json\n{}\n```'
    assert schema_diagnostics(mock_inv(raw, parse=e.ParseStatus.INVALID_JSON, schema=e.SchemaValidationStatus.NOT_ATTEMPTED)) == ("invalid_json",)


def test_unexpected_field_types_do_not_crash_diagnostics():
    raw = json.dumps({"attributes": [{"attribute_id": [], "visibility": "observed", "value": {}}],
                      "answer_vi": None, "disposition": [], "uncertainty": {}, "abstention_reason": None, "source_ids": []})
    flags = schema_diagnostics(mock_inv(raw))
    assert {"invalid_disposition_enum", "invalid_uncertainty_enum", "unknown_attribute_id"} <= set(flags)


def test_absent_and_failed_question_preserve_full_denominators():
    q = e.Question(image_id="i", question_id="q", sample_id="i-q", question="Màu gì?",
                   category=e.QuestionCategory.VISIBLE_ATTRIBUTES)
    target = c.AttributeObservation(attribute_id="coat_color", visibility=c.Visibility.OBSERVED, value=("black",))
    a = e.Annotation(image_id="i", question_id="q", rubric_version="draft", target_attributes=(target,),
        expected_answer="Đen", answerability=e.Answerability.ANSWERABLE, source_required=False,
        provenance=e.AnnotationProvenance(annotator_id="synthetic", reviewed_at="2026-11-30T00:00:00Z", revision="draft"))
    slot = ("i", "q")
    run = {"traces": {}, "q_attempts": {}, "invocations": {}}
    m = summarize_condition(("single_pass", "A"), run, {slot: q}, {slot: a}, {}, {})
    assert m["json_parse_rate"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert m["schema_valid_rate"]["denominator"] == 1
    assert m["failure_rate"]["value"] == 100.0
    assert m["draft_attribute_match_rate"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert m["draft_abstention_disposition_match_rate"]["value"] is None
    assert m["kb_citation_coverage_technical"] is None
