"""Deterministic selection policy on synthetic technical summaries."""
from types import SimpleNamespace

import pytest

from scripts.evaluate_vlm_assistant import CONFIG_PATH, ROOT, digest, json_bytes, load_config, validate_pilot30_plan
from scripts.select_vlm_pilot_pipeline import technical_selection
from src.vlm import contracts as c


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


def test_pilot_configs_preserve_lf_bytes_and_base_hash():
    base_raw = CONFIG_PATH.read_bytes()
    continuation_raw = (ROOT / "configs/experiments/e14_pilot16_continuation.json").read_bytes()
    assert b"\r" not in base_raw
    assert b"\r" not in continuation_raw
    assert digest(base_raw) == c.decode_json(continuation_raw)["base_config_sha256"]


def test_pilot30_extension_rejects_a_pilot16_image(tmp_path):
    base_raw, config, profile, _ = load_config()
    previous = c.decode_json((ROOT / "configs/experiments/e14_pilot16_continuation.json").read_bytes())
    plan = {
        "phase": "pilot", "formal_enabled": False, "revision": "pilot30-local-extension-v1",
        "comparison_group": previous["comparison_group"], "pilot16_continuation_group": "continuation",
        "base_config_sha256": previous["base_config_sha256"], "profile_config_sha256": previous["profile_config_sha256"],
        "original_pending_manifest_sha256": previous["original_pending_manifest_sha256"],
        "expected_extension_images": 14, "expected_extension_questions": 42,
        "expected_total_images": 30, "expected_total_questions": 90,
        "extension_image_ids": ["P40-I09", "P40-I15", "P40-I14", "P40-I26", "P40-I29", "P40-I02", "P40-N03",
                                "P40-I20", "P40-I06", "P40-O02", "P40-N05", "P40-I05", "P40-I22", "P40-O03"],
    }
    completed = tmp_path / plan["pilot16_continuation_group"]
    completed.mkdir()
    decision = {"comparison_group": plan["comparison_group"], "comparison_image_ids": previous["comparison_image_ids"],
                "selected_pipeline": "single_pass"}
    previous_bytes = json_bytes(previous)
    plan["pilot16_plan_sha256"] = digest(previous_bytes)
    (completed / "pilot16_plan.json").write_bytes(previous_bytes)
    for name, key, record in (
        ("run_map.json", "pilot16_run_map_sha256", {
            "phase": "pilot", "formal_enabled": False, "execution_mode": "selected-continuation",
            "selected_pipeline": "single_pass", "pilot16_plan_sha256": plan["pilot16_plan_sha256"],
            "base_config_sha256": plan["base_config_sha256"], "profile_config_sha256": plan["profile_config_sha256"],
        }),
        ("final_status.json", "pilot16_completion_sha256", {
            "state": "COMPLETED", "paired_contract_validation": {"single_pass": {"status": "PASS"}},
        }),
        ("pilot16_aggregate/pilot16_metrics.json", "pilot16_metrics_sha256", {
            "image_count": 16, "question_count": 48, "question_traces": 96, "selected_pipeline": "single_pass",
            "subrun_groups": {"comparison": plan["comparison_group"], "continuation": completed.name},
        }),
    ):
        path = completed / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json_bytes(record)
        path.write_bytes(raw)
        plan[key] = digest(raw)
    candidate_ids = {*(f"P40-I{i:02}" for i in range(30)),
                     *(f"P40-{category}{i:02}" for category in ("N", "O") for i in range(1, 6))}
    corpus = SimpleNamespace(manifest=SimpleNamespace(images=dict.fromkeys(candidate_ids)),
                             original_manifest_sha256=plan["original_pending_manifest_sha256"])
    args = config, base_raw, profile, corpus, decision, completed
    assert len(validate_pilot30_plan(plan, *args)) == 14
    plan["extension_image_ids"][0] = previous["comparison_image_ids"][0]
    with pytest.raises(c.ContractError, match="frozen disjoint"):
        validate_pilot30_plan(plan, *args)
