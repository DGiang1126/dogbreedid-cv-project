"""Deterministic selection policy on synthetic technical summaries."""
from scripts.select_vlm_pilot_pipeline import technical_selection


def pipe(a, b, complete=24, p50=1000):
    return {"variants": {"A": {"valid_results": a, "valid_fraction": a/24, "complete_attribute_slots": complete},
                          "B": {"valid_results": b, "valid_fraction": b/24, "complete_attribute_slots": complete}},
            "successful_new_image_latency_ms": {"p50": p50}}


def test_threshold_is_per_variant_not_average():
    assert technical_selection({"single_pass": pipe(24, 17), "multi_pass": pipe(18, 18)}, .75) == "multi_pass"
    assert technical_selection({"single_pass": pipe(24, 17), "multi_pass": pipe(17, 24)}, .75) is None


def test_worst_case_count_before_total_and_latency():
    assert technical_selection({"single_pass": pipe(24, 18, p50=1000), "multi_pass": pipe(20, 20, p50=2000)}, .75) == "multi_pass"


def test_attribute_completeness_and_latency_tie_break():
    assert technical_selection({"single_pass": pipe(22, 22, 20), "multi_pass": pipe(22, 22, 23)}, .75) == "multi_pass"
    assert technical_selection({"single_pass": pipe(22, 22, p50=2000), "multi_pass": pipe(22, 22, p50=1000)}, .75) == "multi_pass"
    assert technical_selection({"single_pass": pipe(22, 22), "multi_pass": pipe(22, 22)}, .75) == "single_pass"
