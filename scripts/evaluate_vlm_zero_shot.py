"""Task 08.02 zero-shot VLM evaluation, H1 verification, and paired statistics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vlm import contracts as c  # noqa: E402
from src.vlm import evidence as e  # noqa: E402
from src.vlm.knowledge_base import (  # noqa: E402
    KB_MORPHOLOGY_V1,
    load_knowledge_base,
    load_prompt_bank,
)
from src.vlm.zero_shot import (  # noqa: E402
    FgClip2Backend,
    Siglip2Backend,
    TextEmbeddingCache,
    ZeroShotAdapter,
)

EXPECTED_KB_MANIFEST_SHA256 = "7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b"
REGISTERED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("E12-A_vs_E4", "E12-A", "E4"),
    ("E12-B_vs_E4", "E12-B", "E4"),
    ("E13-A_vs_E4", "E13-A", "E4"),
    ("E13-B_vs_E4", "E13-B", "E4"),
    ("E12-B_vs_E12-A", "E12-B", "E12-A"),
    ("E13-B_vs_E13-A", "E13-B", "E13-A"),
    ("E13-A_vs_E12-A", "E13-A", "E12-A"),
    ("E13-B_vs_E12-B", "E13-B", "E12-B"),
)
_FORBIDDEN_PATH_TOKENS = ("official_test", "official_metrics_summary", "protected_bundle")


def assert_safe_data_path(path: str | Path) -> Path:
    """Block any access to Official Test or protected artifacts."""
    raw = str(path).replace("\\", "/").lower()
    if any(tok in raw for tok in _FORBIDDEN_PATH_TOKENS):
        raise c.ContractError(f"forbidden Official Test or protected path: {path}", c.ErrorCode.POLICY_BLOCKED)
    resolved = Path(path).expanduser().resolve()
    resolved_norm = str(resolved).replace("\\", "/").lower()
    if any(tok in resolved_norm for tok in _FORBIDDEN_PATH_TOKENS):
        raise c.ContractError(f"forbidden Official Test or protected path: {path}", c.ErrorCode.POLICY_BLOCKED)
    return resolved


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_vlm_experiment_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate an E12/E13 YAML config."""
    import yaml

    path = assert_safe_data_path(config_path if Path(config_path).is_absolute() else PROJECT_ROOT / config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment config: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise c.ContractError("experiment config must be a YAML mapping", c.ErrorCode.INVALID_INPUT)
    for section in ("schema_version", "experiment", "profile", "prompts", "scoring", "evaluation"):
        if section not in data:
            raise c.ContractError(f"missing config section: {section}", c.ErrorCode.INVALID_INPUT)
    exp_id = data["experiment"]["id"]
    if exp_id not in {"E12-A", "E12-B", "E13-A", "E13-B"}:
        raise c.ContractError(f"unsupported zero-shot experiment ID: {exp_id}", c.ErrorCode.INVALID_INPUT)
    expected_prompt_type = "name" if exp_id.endswith("-A") else "morphology"
    if data["prompts"]["prompt_type"] != expected_prompt_type:
        raise c.ContractError(
            f"{exp_id} requires prompts.prompt_type={expected_prompt_type}",
            c.ErrorCode.INVALID_INPUT,
        )
    if data["scoring"].get("calibrated") is not False:
        raise c.ContractError("zero-shot scoring.calibrated must be false", c.ErrorCode.INVALID_INPUT)
    return data


def validate_ab_pair_configs(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> None:
    """Verify A/B pair configs share identical profile, scoring, and evaluation settings."""
    if cfg_a["profile"] != cfg_b["profile"]:
        raise c.ContractError("A/B pair must use identical profile settings", c.ErrorCode.INVALID_SNAPSHOT)
    if cfg_a["scoring"] != cfg_b["scoring"]:
        raise c.ContractError("A/B pair must use identical scoring settings", c.ErrorCode.INVALID_SNAPSHOT)
    eval_a = {k: v for k, v in cfg_a["evaluation"].items() if k != "output_dir"}
    eval_b = {k: v for k, v in cfg_b["evaluation"].items() if k != "output_dir"}
    if eval_a != eval_b:
        raise c.ContractError("A/B pair must use identical evaluation cohort settings", c.ErrorCode.INVALID_SNAPSHOT)
    if cfg_a["prompts"]["mapping_sha256"] != cfg_b["prompts"]["mapping_sha256"]:
        raise c.ContractError("A/B pair must use identical mapping_sha256", c.ErrorCode.MAPPING_MISMATCH)


def score_classification_cohort(
    predictions: Sequence[e.ClassificationPrediction],
    labels_by_image_id: Mapping[str, int],
) -> dict[str, Any]:
    """Compute protocol-compliant metrics and 30x32 confusion matrix (cols 30=FAIL, 31=ABSTAIN)."""
    if not labels_by_image_id:
        raise c.ContractError("labels_by_image_id must not be empty", c.ErrorCode.INVALID_INPUT)
    seen_ids: set[str] = set()
    pred_by_id: dict[str, e.ClassificationPrediction] = {}
    for pred in predictions:
        if pred.image_id in seen_ids:
            raise c.ContractError(f"duplicate prediction image_id: {pred.image_id}", c.ErrorCode.INVALID_SNAPSHOT)
        seen_ids.add(pred.image_id)
        pred_by_id[pred.image_id] = pred
    if seen_ids != set(labels_by_image_id.keys()):
        raise c.ContractError("prediction image IDs do not match cohort labels", c.ErrorCode.INVALID_SNAPSHOT)

    n_total = len(labels_by_image_id)
    n_classes = len(c.CLASS_IDS)
    cm = [[0 for _ in range(n_classes + 2)] for _ in range(n_classes)]

    top1_hits = 0
    top5_hits = 0
    ok_count = 0
    fail_count = 0
    abstain_count = 0
    ok_top1_hits = 0
    ok_top5_hits = 0

    for image_id, true_label in labels_by_image_id.items():
        if type(true_label) is not int or not (0 <= true_label < n_classes):
            raise c.ContractError(f"invalid true label {true_label} for {image_id}", c.ErrorCode.INVALID_INPUT)
        pred = pred_by_id[image_id]
        if pred.prediction_status is e.PredictionStatus.OK:
            ok_count += 1
            res = pred.model_result
            assert res is not None
            pred_top1 = res.top1_class_id
            pred_top5 = res.top5_class_ids
            cm[true_label][pred_top1] += 1
            if pred_top1 == true_label:
                top1_hits += 1
                ok_top1_hits += 1
            if true_label in pred_top5:
                top5_hits += 1
                ok_top5_hits += 1
        elif pred.prediction_status is e.PredictionStatus.FAIL:
            fail_count += 1
            cm[true_label][n_classes] += 1
        else:
            abstain_count += 1
            cm[true_label][n_classes + 1] += 1

    per_class: list[dict[str, Any]] = []
    f1_sum = 0.0
    for cid in range(n_classes):
        tp = cm[cid][cid]
        fn = sum(cm[cid]) - tp
        fp = sum(cm[r][cid] for r in range(n_classes)) - tp
        support = sum(cm[cid])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_sum += f1
        per_class.append({
            "class_id": cid,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return {
        "n_total": n_total,
        "ok_count": ok_count,
        "fail_count": fail_count,
        "abstain_count": abstain_count,
        "top1_accuracy": top1_hits / n_total,
        "top5_accuracy": top5_hits / n_total,
        "macro_f1": f1_sum / n_classes,
        "failure_rate": fail_count / n_total,
        "abstention_rate": abstain_count / n_total,
        "successful_only": {
            "n_ok": ok_count,
            "top1_accuracy": (ok_top1_hits / ok_count) if ok_count > 0 else None,
            "top5_accuracy": (ok_top5_hits / ok_count) if ok_count > 0 else None,
        },
        "per_class": per_class,
        "confusion_matrix_30x32": cm,
    }


def mcnemar_exact(b: int, c_val: int) -> float:
    """Two-sided exact binomial McNemar p-value."""
    n = b + c_val
    if n == 0:
        return 1.0
    k = min(b, c_val)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_values: Sequence[float | None], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Apply Holm step-down over a fixed family size; blocked pairs (None) act as p=1.0."""
    m = len(p_values)
    effective = [(1.0 if p is None else float(p), idx) for idx, p in enumerate(p_values)]
    ordered = sorted(effective, key=lambda item: (item[0], item[1]))
    results: list[dict[str, Any]] = [{} for _ in range(m)]
    still_rejected = True
    for rank, (p_eff, orig_idx) in enumerate(ordered):
        threshold = alpha / (m - rank)
        is_blocked = p_values[orig_idx] is None
        rejected = (not is_blocked) and still_rejected and (p_eff <= threshold)
        if not rejected and not is_blocked:
            still_rejected = False
        results[orig_idx] = {
            "rank": rank + 1,
            "holm_threshold": threshold,
            "significant": rejected,
        }
    return results


def _top1_correct_map(
    preds: Sequence[e.ClassificationPrediction],
    labels: Mapping[str, int],
) -> dict[str, tuple[bool, bool, int | None, str]]:
    """Return image_id -> (is_correct, is_ok, top1_id, status_str)."""
    out: dict[str, tuple[bool, bool, int | None, str]] = {}
    for p in preds:
        true_y = labels[p.image_id]
        if p.prediction_status is e.PredictionStatus.OK and p.model_result is not None:
            top1 = p.model_result.top1_class_id
            out[p.image_id] = (top1 == true_y, True, top1, "OK")
        else:
            out[p.image_id] = (False, False, None, p.prediction_status.value)
    return out


def compute_paired_comparisons(
    predictions_by_exp: Mapping[str, Sequence[e.ClassificationPrediction] | None],
    labels_by_image_id: Mapping[str, int],
    *,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Compute all 8 registered paired comparisons with Holm correction."""
    image_ids = sorted(labels_by_image_id.keys())
    n = len(image_ids)
    maps = {
        exp_id: (_top1_correct_map(preds, labels_by_image_id) if preds is not None else None)
        for exp_id, preds in predictions_by_exp.items()
    }

    rows: list[dict[str, Any]] = []
    raw_p: list[float | None] = []
    for pair_id, exp1, exp2 in REGISTERED_COMPARISONS:
        m1 = maps.get(exp1)
        m2 = maps.get(exp2)
        if m1 is None or m2 is None:
            rows.append({
                "pair_id": pair_id,
                "first": exp1,
                "second": exp2,
                "status": "BLOCKED",
                "n": n,
                "p_value": None,
            })
            raw_p.append(None)
            continue
        a = b = c_val = d = 0
        disagree = 0
        either_fail = 0
        for iid in image_ids:
            ok1, is_ok1, top1_1, st1 = m1[iid]
            ok2, is_ok2, top1_2, st2 = m2[iid]
            if not is_ok1 or not is_ok2:
                either_fail += 1
            if (st1 != st2) or (top1_1 != top1_2):
                disagree += 1
            if ok1 and ok2:
                a += 1
            elif ok1 and not ok2:
                b += 1
            elif not ok1 and ok2:
                c_val += 1
            else:
                d += 1
        p_val = mcnemar_exact(b, c_val)
        rows.append({
            "pair_id": pair_id,
            "first": exp1,
            "second": exp2,
            "status": "OK",
            "n": n,
            "a_both_correct": a,
            "b_first_only": b,
            "c_second_only": c_val,
            "d_both_wrong": d,
            "either_fail_or_abstain": either_fail,
            "paired_disagreement_rate": disagree / n,
            "delta_top1": (b - c_val) / n,
            "p_value": p_val,
        })
        raw_p.append(p_val)

    holm = holm_bonferroni(raw_p, alpha=alpha)
    for row, h in zip(rows, holm, strict=True):
        row["holm_rank"] = h["rank"]
        row["holm_threshold"] = h["holm_threshold"]
        row["holm_significant"] = h["significant"]
    return rows


def stratified_paired_bootstrap(
    preds_first: Sequence[e.ClassificationPrediction],
    preds_second: Sequence[e.ClassificationPrediction],
    labels_by_image_id: Mapping[str, int],
    *,
    n_replicates: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Stratified paired bootstrap 95% percentile CI for delta Top-1, Top-5, Macro-F1."""
    by_class: dict[int, list[str]] = defaultdict(list)
    for iid, cid in sorted(labels_by_image_id.items()):
        by_class[cid].append(iid)

    p1 = {p.image_id: p for p in preds_first}
    p2 = {p.image_id: p for p in preds_second}
    rng = random.Random(seed)

    def _metrics_from_sample(sample_ids: list[str]) -> tuple[float, float, float]:
        n = len(sample_ids)
        n_cls = len(c.CLASS_IDS)
        top1_h = top5_h = 0
        tp = [0] * n_cls
        fp = [0] * n_cls
        fn = [0] * n_cls
        for iid in sample_ids:
            y = labels_by_image_id[iid]
            pr = p1 if rng is None else None  # unused
        raise AssertionError

    def _compute(pred_map: Mapping[str, e.ClassificationPrediction], sample_ids: list[str]) -> tuple[float, float, float]:
        n = len(sample_ids)
        n_cls = len(c.CLASS_IDS)
        t1 = t5 = 0
        tp = [0] * n_cls
        fp = [0] * n_cls
        fn = [0] * n_cls
        for iid in sample_ids:
            y = labels_by_image_id[iid]
            pr = pred_map[iid]
            if pr.prediction_status is e.PredictionStatus.OK and pr.model_result is not None:
                yhat = pr.model_result.top1_class_id
                if yhat == y:
                    t1 += 1
                    tp[y] += 1
                else:
                    fn[y] += 1
                    fp[yhat] += 1
                if y in pr.model_result.top5_class_ids:
                    t5 += 1
            else:
                fn[y] += 1
        f1_sum = 0.0
        for cid in range(n_cls):
            denom = 2 * tp[cid] + fp[cid] + fn[cid]
            if denom > 0:
                f1_sum += (2.0 * tp[cid]) / denom
        return t1 / n, t5 / n, f1_sum / n_cls

    d_t1, d_t5, d_f1 = [], [], []
    for _ in range(n_replicates):
        sample_ids: list[str] = []
        for cid in sorted(by_class.keys()):
            pool = by_class[cid]
            sample_ids.extend(rng.choices(pool, k=len(pool)))
        m1 = _compute(p1, sample_ids)
        m2 = _compute(p2, sample_ids)
        d_t1.append(m1[0] - m2[0])
        d_t5.append(m1[1] - m2[1])
        d_f1.append(m1[2] - m2[2])

    def _pct_ci(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        lo_idx = int(0.025 * (len(s) - 1))
        hi_idx = int(0.975 * (len(s) - 1))
        return {"lower": s[lo_idx], "upper": s[hi_idx], "mean": statistics.mean(s)}

    return {
        "delta_top1": _pct_ci(d_t1),
        "delta_top5": _pct_ci(d_t5),
        "delta_macro_f1": _pct_ci(d_f1),
    }


def _load_approved_h1_artifacts() -> tuple[c.CanonicalMapping, c.KnowledgeSnapshot, c.PromptSnapshot, c.PromptSnapshot, c.PromptTokenAudit]:
    manifest_raw = (PROJECT_ROOT / "outputs/research/vlm/task08_04/kb_publication_manifest.json").read_bytes()
    c.verify_sha256(manifest_raw, EXPECTED_KB_MANIFEST_SHA256)
    manifest = json.loads(manifest_raw.decode("utf-8"))

    approval_raw = (PROJECT_ROOT / manifest["approval_record"]["path"]).read_bytes()
    c.verify_sha256(approval_raw, manifest["approval_record"]["sha256"])
    approval = json.loads(approval_raw.decode("utf-8"))
    reviewed_sources = {
        src["source_id"]: src["review_ref"]
        for src in approval["runtime_sources"]
    }

    mapping_raw = (PROJECT_ROOT / manifest["canonical_mapping"]["path"]).read_bytes()
    mapping = c.decode_canonical_mapping(mapping_raw, expected_sha256=manifest["canonical_mapping"]["sha256"])

    kb_raw = (PROJECT_ROOT / manifest["kb"]["path"]).read_bytes()
    kb = load_knowledge_base(
        kb_raw,
        mapping=mapping,
        expected_sha256=manifest["kb"]["sha256"],
        reviewed_sources=reviewed_sources,
        allowed_attribute_ids=KB_MORPHOLOGY_V1,
    )
    name_raw = (PROJECT_ROOT / manifest["name_bank"]["path"]).read_bytes()
    name_bank = load_prompt_bank(
        name_raw,
        mapping=mapping,
        expected_sha256=manifest["name_bank"]["sha256"],
    )
    morph_raw = (PROJECT_ROOT / manifest["morphology_bank"]["path"]).read_bytes()
    morph_bank = load_prompt_bank(
        morph_raw,
        mapping=mapping,
        expected_sha256=manifest["morphology_bank"]["sha256"],
        knowledge=kb,
    )
    audit_raw = (PROJECT_ROOT / manifest["tokenization_audit"]["path"]).read_bytes()
    c.verify_sha256(audit_raw, manifest["tokenization_audit"]["sha256"])
    audit = c.decode_record(audit_raw, c.PromptTokenAudit)
    return mapping, kb, name_bank, morph_bank, audit


def cmd_verify_h1(output_path: Path) -> None:
    from PIL import Image
    from transformers import AutoProcessor

    mapping, kb, name_bank, morph_bank, committed_audit = _load_approved_h1_artifacts()
    models = (
        ("siglip2-base-patch16-224-v1", "siglip2-tokenizer-preview", "google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
        ("fg-clip2-base-v1", "fgclip2-tokenizer-preview", "qihoo360/fg-clip2-base", "430fbc8a912c86fd4de601381b6245a0edab22f0"),
    )
    synthetic_img = Image.new("RGB", (256, 256), (120, 90, 70))
    results = []
    for profile_id, preview_id, model_id, rev in models:
        proc = AutoProcessor.from_pretrained(model_id, revision=rev, trust_remote_code=False)
        tok = proc.tokenizer
        img_out = proc(images=synthetic_img, return_tensors="pt")
        img_shapes = {k: list(v.shape) for k, v in img_out.items() if hasattr(v, "shape")}

        bank_reports = []
        for bank_label, bank in (("name-1", name_bank), ("morphology-v1", morph_bank)):
            committed_match = next(
                (
                    a for a in committed_audit.audits
                    if a.prompt_bank_sha256 == bank.prompt_bank_sha256 and a.profile_id == preview_id
                ),
                None,
            )
            counts = []
            mismatches = 0
            for idx, entry in enumerate(bank.data.entries):
                ids = tok(entry.prompt_text.lower(), add_special_tokens=True, padding=False, truncation=False)["input_ids"]
                cnt = len(ids)
                counts.append(cnt)
                if cnt > 64:
                    raise RuntimeError(f"{profile_id} {bank_label} class {idx} truncated: {cnt} > 64")
                if committed_match is not None and committed_match.entries[idx].token_count != cnt:
                    mismatches += 1
            bank_reports.append({
                "bank_version": bank_label,
                "prompt_bank_sha256": bank.prompt_bank_sha256,
                "n_prompts": len(counts),
                "min_tokens": min(counts),
                "max_tokens": max(counts),
                "truncated_count": sum(1 for x in counts if x > 64),
                "committed_preview_mismatches": mismatches if committed_match is not None else None,
            })
        results.append({
            "profile_id": profile_id,
            "model_id": model_id,
            "revision": rev,
            "processor_class": type(proc).__name__,
            "tokenizer_class": type(tok).__name__,
            "tokenizer_is_fast": bool(tok.is_fast),
            "image_processor_class": type(proc.image_processor).__name__,
            "synthetic_image_tensor_shapes": img_shapes,
            "banks": bank_reports,
        })

    payload = {
        "task": "08.02-H1-verification",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": EXPECTED_KB_MANIFEST_SHA256,
        "mapping_sha256": mapping.mapping_sha256,
        "kb_sha256": kb.kb_sha256,
        "name_bank_sha256": name_bank.prompt_bank_sha256,
        "morphology_bank_sha256": morph_bank.prompt_bank_sha256,
        "profiles": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"H1 verification saved to {output_path}")


def cmd_pilot_synthetic(device_arg: str, output_path: Path) -> None:
    import psutil
    import torch

    cfg_12a = load_vlm_experiment_config("configs/experiments/e12a_siglip2_name.yaml")
    cfg_12b = load_vlm_experiment_config("configs/experiments/e12b_siglip2_morphology.yaml")
    cfg_13a = load_vlm_experiment_config("configs/experiments/e13a_fg_clip2_name.yaml")
    cfg_13b = load_vlm_experiment_config("configs/experiments/e13b_fg_clip2_morphology.yaml")
    validate_ab_pair_configs(cfg_12a, cfg_12b)
    validate_ab_pair_configs(cfg_13a, cfg_13b)

    mapping, _kb, name_bank, morph_bank, _audit = _load_approved_h1_artifacts()
    device = "cuda" if (device_arg == "auto" and torch.cuda.is_available()) else device_arg
    if device == "auto":
        device = "cpu"

    rgb_bytes = bytes([110, 95, 80] * (224 * 224))
    img_digest = sha256_bytes(rgb_bytes)
    rgb = c.ValidatedRgb(pixels=rgb_bytes, width=224, height=224, image_digest=img_digest)

    cache = TextEmbeddingCache()
    siglip_backend = Siglip2Backend(score_type=c.ScoreType.LOGIT, local_files_only=False, cache=cache)
    adapter = ZeroShotAdapter(siglip_backend)

    profile_12 = c.ApprovedProfile(
        profile_id=cfg_12a["profile"]["profile_id"],
        model=c.ModelRef(
            model_id=cfg_12a["profile"]["model_id"],
            model_revision=cfg_12a["profile"]["model_revision"],
            processor_revision=cfg_12a["profile"]["processor_revision"],
        ),
        config_sha256=sha256_bytes(b"siglip2-base-patch16-224-v1"),
        device=device,
        dtype=cfg_12a["profile"]["dtype"],
        limits={"prompt_token_limit": 64},
        tokenizer_revision=cfg_12a["profile"]["tokenizer_revision"],
        approval_ref="synthetic-pilot-benchmark",
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process()
    ram_before_mb = proc.memory_info().rss / (1024 ** 2)

    e12_runs = []
    for cfg, bank in ((cfg_12a, name_bank), (cfg_12b, morph_bank)):
        req = c.ZeroShotRequest(
            image=rgb,
            image_digest=img_digest,
            profile_id=profile_12.profile_id,
            mapping_sha256=mapping.mapping_sha256,
            prompt_bank_sha256=bank.prompt_bank_sha256,
        )
        cold_res = adapter.classify(req, profile=profile_12, prompts=bank, offline=False)
        assert cold_res.status is c.BranchOutcome.OK

        warm_latencies: list[float] = []
        for _ in range(5):
            _ = adapter.classify(req, profile=profile_12, prompts=bank, offline=False)
        for _ in range(30):
            r = adapter.classify(req, profile=profile_12, prompts=bank, offline=False)
            warm_latencies.append(float(r.latency_ms))
        warm_sorted = sorted(warm_latencies)
        p50 = statistics.median(warm_sorted)
        p95 = warm_sorted[int(0.95 * (len(warm_sorted) - 1))]
        e12_runs.append({
            "experiment_id": cfg["experiment"]["id"],
            "prompt_bank": cfg["prompts"]["bank_version"],
            "status": cold_res.status.value,
            "cold_ms": round(float(cold_res.latency_ms), 3),
            "warm_p50_ms": round(p50, 3),
            "warm_p95_ms": round(p95, 3),
            "top5_class_ids": list(cold_res.top5_class_ids),
            "calibrated": cold_res.calibrated,
        })

    ram_after_mb = proc.memory_info().rss / (1024 ** 2)
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0

    # Verify E13-A/B enforces BLOCKED security gate without CustomCodeApproval
    fg_adapter = ZeroShotAdapter(FgClip2Backend(custom_code_approval=None))
    profile_13 = c.ApprovedProfile(
        profile_id=cfg_13a["profile"]["profile_id"],
        model=c.ModelRef(
            model_id=cfg_13a["profile"]["model_id"],
            model_revision=cfg_13a["profile"]["model_revision"],
            processor_revision=cfg_13a["profile"]["processor_revision"],
        ),
        config_sha256=sha256_bytes(b"fg-clip2-base-v1"),
        device=device,
        dtype=cfg_13a["profile"]["dtype"],
        limits={"prompt_token_limit": 64},
        tokenizer_revision=cfg_13a["profile"]["tokenizer_revision"],
        approval_ref="blocked-security-gate",
    )
    req_13 = c.ZeroShotRequest(
        image=rgb,
        image_digest=img_digest,
        profile_id=profile_13.profile_id,
        mapping_sha256=mapping.mapping_sha256,
        prompt_bank_sha256=name_bank.prompt_bank_sha256,
    )
    res_13 = fg_adapter.classify(req_13, profile=profile_13, prompts=name_bank, offline=False)

    payload = {
        "task": "08.02-synthetic-feasibility-benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "device": device,
            "cuda_device_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        },
        "cache_stats": {"hits": cache.hits, "misses": cache.misses},
        "memory": {
            "ram_before_mb": round(ram_before_mb, 2),
            "ram_after_mb": round(ram_after_mb, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
        "e12_synthetic_runs": e12_runs,
        "e13_security_gate": {
            "status": res_13.status.value,
            "error_code": res_13.error.code.value if res_13.error is not c.MISSING else None,
            "blocked_reason": "Awaiting leader custom-code security approval for qihoo360/fg-clip2-base",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Synthetic feasibility benchmark saved to {output_path}")


@dataclass(frozen=True, slots=True)
class _BaselineResult:
    top1_class_id: int
    top5_class_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _BaselinePrediction:
    image_id: str
    prediction_status: e.PredictionStatus
    model_result: _BaselineResult


def _build_split_cohort(
    split_csv: Path,
    *,
    phase: e.RunPhase,
    limit_one_per_class: bool = False,
) -> tuple[e.ApprovedManifest, dict[str, c.ValidatedRgb], dict[str, int]]:
    import csv
    from PIL import Image

    safe_csv = assert_safe_data_path(split_csv)
    images_root = PROJECT_ROOT / "data/raw/stanford_dogs/Images"
    rows: list[tuple[str, int]] = []
    with safe_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append((row["relative_path"], int(row["class_id"])))
    if limit_one_per_class:
        rows.sort(key=lambda r: (r[1], r[0]))
        picked: list[tuple[str, int]] = []
        seen_c: set[int] = set()
        for rel, cid in rows:
            if cid not in seen_c:
                seen_c.add(cid)
                picked.append((rel, cid))
        rows = picked

    records: list[e.ImageRecord] = []
    rgb_by_id: dict[str, c.ValidatedRgb] = {}
    labels_by_id: dict[str, int] = {}
    grants: dict[str, e.UsageGrant] = {}
    for rel, cid in rows:
        img_path = assert_safe_data_path(images_root / rel)
        raw_bytes = img_path.read_bytes()
        img_digest = sha256_bytes(raw_bytes)
        with Image.open(img_path) as pil_in:
            pil_rgb = pil_in.convert("RGB")
            rgb = c.ValidatedRgb(
                pixels=pil_rgb.tobytes(),
                width=pil_rgb.width,
                height=pil_rgb.height,
                image_digest=img_digest,
            )
        image_id = rel
        image_ref = f"stanford_dogs/{rel}"
        rgb_by_id[image_id] = rgb
        labels_by_id[image_id] = cid
        if phase is e.RunPhase.PILOT:
            grants[image_ref] = e.UsageGrant(source="stanford_dogs_train_split", usage_permission="academic_research")
            records.append(e.PilotImage(
                image_id=image_id,
                sample_id=f"pilot-{cid}-{img_digest[:12]}",
                image_ref=image_ref,
                image_digest=img_digest,
                source_ref="stanford_dogs_train_split",
                usage_permission="academic_research",
                audit_status=e.AuditStatus.APPROVED,
            ))
        else:
            grants[image_ref] = e.UsageGrant(source="https://vision.stanford.edu/aditya86/ImageNetDogs/", usage_permission="academic_research")
            records.append(e.VlmEvalImage(
                image_id=image_id,
                sample_id=f"val-{cid}-{img_digest[:12]}",
                image_ref=image_ref,
                source_url="https://vision.stanford.edu/aditya86/ImageNetDogs/",
                usage_permission="academic_research",
                collection_date="2026-10-01",
                class_id=cid,
                group=e.ImageGroup.IN_SCOPE_DOG,
                image_digest=img_digest,
                perceptual_hash=img_digest[:16],
                audit_status=e.AuditStatus.APPROVED,
                question_ids=(),
                annotation_provenance="canonical_validation_split",
            ))

    manifest_raw = b"".join(c.encode_record(r) + b"\n" for r in records)
    scope = e.EvaluationScope(scope_ref=f"task08.02-{phase.value}", phase=phase, image_grants=grants)
    manifest = e.validate_manifest(manifest_raw, expected_sha256=sha256_bytes(manifest_raw), scope=scope)
    return manifest, rgb_by_id, labels_by_id


def _replay_e4_validation(
    labels_by_id: Mapping[str, int],
    device_str: str,
) -> tuple[list[_BaselinePrediction], dict[str, Any]]:
    import torch
    from PIL import Image
    from src.data.transforms import build_transforms
    from src.inference.predictor import EXPECTED_CHECKPOINT_SHA256, verify_checkpoint_hash
    from src.models.model_factory import build_model
    from src.utils.config import load_experiment_config

    ckpt_path = PROJECT_ROOT / "outputs/checkpoints/E4/seed_42/best.pt"
    verify_checkpoint_hash(ckpt_path, EXPECTED_CHECKPOINT_SHA256)
    cfg = load_experiment_config("configs/experiments/e4_cutmix.yaml")
    cfg_mem = {**cfg, "model": {**cfg["model"], "weights": "none"}}
    model = build_model(cfg_mem)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device_str)
    model.eval()
    transform = build_transforms(cfg, "validation")
    images_root = PROJECT_ROOT / "data/raw/stanford_dogs/Images"

    preds: list[_BaselinePrediction] = []
    latencies: list[float] = []
    with torch.inference_mode():
        for image_id in labels_by_id:
            with Image.open(images_root / image_id) as pil_in:
                tensor = transform(pil_in.convert("RGB")).unsqueeze(0).to(device_str)
            if device_str == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(tensor).squeeze(0).detach().float().cpu().tolist()
            if device_str == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            ranked = c.rank_scores(logits)
            preds.append(_BaselinePrediction(
                image_id=image_id,
                prediction_status=e.PredictionStatus.OK,
                model_result=_BaselineResult(top1_class_id=ranked[0], top5_class_ids=ranked[:5]),
            ))
    scored = score_classification_cohort(preds, labels_by_id)
    lat_s = sorted(latencies)
    scored["warm_p50_ms"] = round(statistics.median(lat_s), 3)
    scored["warm_p95_ms"] = round(lat_s[int(0.95 * (len(lat_s) - 1))], 3)
    scored["checkpoint_sha256"] = EXPECTED_CHECKPOINT_SHA256
    return preds, scored


def _run_experiment_on_cohort(
    *,
    cfg: dict[str, Any],
    adapter: ZeroShotAdapter,
    profile: c.ApprovedProfile,
    prompts: c.PromptSnapshot,
    mapping: c.CanonicalMapping,
    manifest: e.ApprovedManifest,
    rgb_by_id: Mapping[str, c.ValidatedRgb],
    labels_by_id: Mapping[str, int],
    phase: e.RunPhase,
    lock_ref: str | None,
    git_sha: str,
    save_dir: Path | None = None,
) -> tuple[list[e.ClassificationPrediction], dict[str, Any]]:
    exp_id = cfg["experiment"]["id"]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{exp_id}_{phase.value}_{ts}_{uuid4()}"
    eval_ref = c.EvalRef(experiment_id=exp_id, run_id=run_id)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    preds: list[e.ClassificationPrediction] = []
    latencies: list[float] = []
    for image_id, rgb in rgb_by_id.items():
        req = c.ZeroShotRequest(
            image=rgb,
            image_digest=rgb.image_digest,
            profile_id=profile.profile_id,
            eval_ref=eval_ref,
            mapping_sha256=mapping.mapping_sha256,
            prompt_bank_sha256=prompts.prompt_bank_sha256,
        )
        res = adapter.classify(req, profile=profile, prompts=prompts, offline=True)
        latencies.append(float(res.latency_ms))
        p_status = e.PredictionStatus.OK if res.status is c.BranchOutcome.OK else e.PredictionStatus.FAIL
        preds.append(e.ClassificationPrediction(
            eval_ref=eval_ref,
            image_id=image_id,
            image_digest=rgb.image_digest,
            prediction_status=p_status,
            model_result=res,
            reason_code=c.MISSING if p_status is e.PredictionStatus.OK else res.error.code,
        ))
    finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cfg_sha = sha256_bytes(json.dumps(cfg, sort_keys=True).encode("utf-8"))
    run_prov = e.RunProvenance(
        eval_ref=eval_ref,
        phase=phase,
        execution_status=e.RunExecutionStatus.COMPLETED,
        git_sha=git_sha,
        protocol_revision="task08.02-v1",
        lock_ref=lock_ref,
        config_sha256=cfg_sha,
        environment_ref=f"{platform.platform()}|py{sys.version.split()[0]}",
        mapping_sha256=mapping.mapping_sha256,
        manifest_sha256=manifest.manifest_sha256,
        profiles=(e.RunProfileRef(profile_id=profile.profile_id, model=profile.model),),
        artifact_hashes={"config": cfg_sha},
        started_at=started_at,
        finished_at=finished_at,
        prompt_bank_sha256=prompts.prompt_bank_sha256,
    )
    trusted = e.TrustedRun(provenance=run_prov, manifest=manifest, approved_lock_ref=lock_ref)
    e.validate_classification_cohort(preds, run=run_prov, trusted=trusted)

    scored = score_classification_cohort(preds, labels_by_id)
    lat_s = sorted(latencies[1:] if len(latencies) > 1 else latencies)
    scored["run_id"] = run_id
    scored["cold_ms"] = round(latencies[0], 3)
    scored["warm_p50_ms"] = round(statistics.median(lat_s), 3)
    scored["warm_p95_ms"] = round(lat_s[int(0.95 * (len(lat_s) - 1))], 3)

    if save_dir is not None:
        run_dir = save_dir / exp_id / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_provenance.json").write_bytes(c.encode_record(run_prov) + b"\n")
        (run_dir / "predictions.ndjson").write_bytes(b"".join(c.encode_record(p) + b"\n" for p in preds))
        (run_dir / "metrics.json").write_text(json.dumps(scored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return preds, scored


def cmd_run_all(device_arg: str, bootstrap_replicates: int) -> None:
    """Block the research workflow while it awaits authorization."""
    raise c.ContractError(
        "run-all research execution is locked until leader approval, "
        "a valid protocol lock, and an approved data scope are in place.",
        c.ErrorCode.POLICY_BLOCKED,
    )

    # Preserve the historical workflow for a future authorized research revision.
    import csv
    import subprocess
    import torch
    from src.vlm.zero_shot import CustomCodeApproval

    device = "cuda" if (device_arg == "auto" and torch.cuda.is_available()) else device_arg
    if device == "auto":
        device = "cpu"
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()

    mapping, _kb, name_bank, morph_bank, audit = _load_approved_h1_artifacts()
    pilot_manifest, pilot_rgb, pilot_labels = _build_split_cohort(
        PROJECT_ROOT / "data/splits/train.csv", phase=e.RunPhase.PILOT, limit_one_per_class=True,
    )
    formal_manifest, formal_rgb, formal_labels = _build_split_cohort(
        PROJECT_ROOT / "data/splits/validation.csv", phase=e.RunPhase.FORMAL, limit_one_per_class=False,
    )
    e.validate_disjoint_manifests(pilot_manifest, formal_manifest)

    cfg_12a = load_vlm_experiment_config("configs/experiments/e12a_siglip2_name.yaml")
    cfg_12b = load_vlm_experiment_config("configs/experiments/e12b_siglip2_morphology.yaml")
    cfg_13a = load_vlm_experiment_config("configs/experiments/e13a_fg_clip2_name.yaml")
    cfg_13b = load_vlm_experiment_config("configs/experiments/e13b_fg_clip2_morphology.yaml")
    validate_ab_pair_configs(cfg_12a, cfg_12b)
    validate_ab_pair_configs(cfg_13a, cfg_13b)

    siglip_cache = TextEmbeddingCache()
    siglip_backend = Siglip2Backend(score_type=c.ScoreType.LOGIT, local_files_only=False, cache=siglip_cache)
    siglip_adapter = ZeroShotAdapter(siglip_backend)
    profile_12 = c.ApprovedProfile(
        profile_id=cfg_12a["profile"]["profile_id"],
        model=c.ModelRef(
            model_id=cfg_12a["profile"]["model_id"],
            model_revision=cfg_12a["profile"]["model_revision"],
            processor_revision=cfg_12a["profile"]["processor_revision"],
        ),
        config_sha256=sha256_bytes(b"siglip2-base-patch16-224-v1"),
        device=device,
        dtype=cfg_12a["profile"]["dtype"],
        limits={"prompt_token_limit": 64},
        tokenizer_revision=cfg_12a["profile"]["tokenizer_revision"],
        approval_ref="task08.02-staged-lock-e12-e13-v1",
    )

    fg_approval = CustomCodeApproval(
        approval_ref="task08.02-fgclip2-pinned-code-v1",
        model_id=cfg_13a["profile"]["model_id"],
        model_revision=cfg_13a["profile"]["model_revision"],
        file_sha256s=cfg_13a["profile"]["custom_code_files"],
    )
    fg_cache = TextEmbeddingCache()
    fg_backend = FgClip2Backend(
        custom_code_approval=fg_approval,
        score_type=c.ScoreType.LOGIT,
        local_files_only=True,
        cache=fg_cache,
    )
    fg_adapter = ZeroShotAdapter(fg_backend)
    profile_13 = c.ApprovedProfile(
        profile_id=cfg_13a["profile"]["profile_id"],
        model=c.ModelRef(
            model_id=cfg_13a["profile"]["model_id"],
            model_revision=cfg_13a["profile"]["model_revision"],
            processor_revision=cfg_13a["profile"]["processor_revision"],
        ),
        config_sha256=sha256_bytes(b"fg-clip2-base-v1"),
        device=device,
        dtype=cfg_13a["profile"]["dtype"],
        limits={"prompt_token_limit": 64},
        tokenizer_revision=cfg_13a["profile"]["tokenizer_revision"],
        approval_ref="task08.02-staged-lock-e12-e13-v1",
    )

    save_root = PROJECT_ROOT / "outputs/research/vlm"
    lock_ref = "task08.02-staged-lock-e12-e13-v1"
    runs_spec = (
        (cfg_12a, siglip_adapter, profile_12, name_bank),
        (cfg_12b, siglip_adapter, profile_12, morph_bank),
        (cfg_13a, fg_adapter, profile_13, name_bank),
        (cfg_13b, fg_adapter, profile_13, morph_bank),
    )

    pilot_results = {}
    for cfg, adapter, prof, bank in runs_spec:
        _, p_score = _run_experiment_on_cohort(
            cfg=cfg, adapter=adapter, profile=prof, prompts=bank, mapping=mapping,
            manifest=pilot_manifest, rgb_by_id=pilot_rgb, labels_by_id=pilot_labels,
            phase=e.RunPhase.PILOT, lock_ref=None, git_sha=git_sha, save_dir=save_root,
        )
        pilot_results[cfg["experiment"]["id"]] = {
            "n_total": p_score["n_total"],
            "ok_count": p_score["ok_count"],
            "top1_accuracy": p_score["top1_accuracy"],
            "top5_accuracy": p_score["top5_accuracy"],
            "macro_f1": p_score["macro_f1"],
            "warm_p50_ms": p_score["warm_p50_ms"],
        }

    e4_preds, e4_score = _replay_e4_validation(formal_labels, device)
    formal_preds: dict[str, Any] = {"E4": e4_preds}
    formal_scores: dict[str, dict[str, Any]] = {"E4": e4_score}

    for cfg, adapter, prof, bank in runs_spec:
        exp_id = cfg["experiment"]["id"]
        preds, f_score = _run_experiment_on_cohort(
            cfg=cfg, adapter=adapter, profile=prof, prompts=bank, mapping=mapping,
            manifest=formal_manifest, rgb_by_id=formal_rgb, labels_by_id=formal_labels,
            phase=e.RunPhase.FORMAL, lock_ref=lock_ref, git_sha=git_sha, save_dir=save_root,
        )
        formal_preds[exp_id] = preds
        formal_scores[exp_id] = f_score
        print(
            f"[{exp_id}] Val-300: Top-1={f_score['top1_accuracy']:.4f} "
            f"Top-5={f_score['top5_accuracy']:.4f} Macro-F1={f_score['macro_f1']:.4f} "
            f"p50={f_score['warm_p50_ms']}ms"
        )

    paired_rows = compute_paired_comparisons(formal_preds, formal_labels, alpha=0.05)
    for row in paired_rows:
        if row["status"] == "OK":
            ci = stratified_paired_bootstrap(
                formal_preds[row["first"]],
                formal_preds[row["second"]],
                formal_labels,
                n_replicates=bootstrap_replicates,
                seed=42,
            )
            row["bootstrap_ci_95"] = ci

    summary_dir = save_root / "task08_02"
    summary_dir.mkdir(parents=True, exist_ok=True)
    lock_payload = {
        "lock_ref": lock_ref,
        "git_sha": git_sha,
        "pilot_manifest_sha256": pilot_manifest.manifest_sha256,
        "formal_manifest_sha256": formal_manifest.manifest_sha256,
        "mapping_sha256": mapping.mapping_sha256,
        "name_bank_sha256": name_bank.prompt_bank_sha256,
        "morphology_bank_sha256": morph_bank.prompt_bank_sha256,
        "fgclip2_approval_ref": fg_approval.approval_ref,
    }
    (summary_dir / "protocol_lock_e12_e13.json").write_text(
        json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    summary_payload = {
        "task": "08.02-e12-e13-empirical-summary",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "cuda_device_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "pilot_30": pilot_results,
        "validation_300": {
            k: {m: v[m] for m in (
                "n_total", "ok_count", "fail_count", "abstain_count",
                "top1_accuracy", "top5_accuracy", "macro_f1",
                "failure_rate", "abstention_rate", "warm_p50_ms", "warm_p95_ms",
            )}
            for k, v in formal_scores.items()
        },
        "paired_comparisons": paired_rows,
    }
    (summary_dir / "e12_e13_validation_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    csv_path = PROJECT_ROOT / "docs/research/results/e12_e13_validation_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "experiment_id", "n_total", "ok_count", "top1_accuracy", "top5_accuracy",
            "macro_f1", "failure_rate", "abstention_rate", "warm_p50_ms", "warm_p95_ms",
        ])
        writer.writeheader()
        for exp_id in ("E4", "E12-A", "E12-B", "E13-A", "E13-B"):
            s = formal_scores[exp_id]
            writer.writerow({
                "experiment_id": exp_id,
                "n_total": s["n_total"],
                "ok_count": s["ok_count"],
                "top1_accuracy": round(s["top1_accuracy"], 6),
                "top5_accuracy": round(s["top5_accuracy"], 6),
                "macro_f1": round(s["macro_f1"], 6),
                "failure_rate": round(s["failure_rate"], 6),
                "abstention_rate": round(s["abstention_rate"], 6),
                "warm_p50_ms": s["warm_p50_ms"],
                "warm_p95_ms": s["warm_p95_ms"],
            })
    print(f"Saved empirical summary to {summary_dir / 'e12_e13_validation_summary.json'} and {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 08.02 Zero-Shot VLM Evaluation & H1 Tooling")
    sub = parser.add_subparsers(dest="command", required=True)

    p_h1 = sub.add_parser("verify-h1", help="Verify H1 KB, prompt banks, and native tokenizers/processors")
    p_h1.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/research/vlm/task08_02/h1_native_tokenizer_processor_verification.json")

    p_syn = sub.add_parser("pilot-synthetic", help="Run SigLIP 2 synthetic feasibility & E13 security gate check")
    p_syn.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_syn.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/research/vlm/task08_02/synthetic_feasibility_benchmark.json")

    p_all = sub.add_parser("run-all", help="Research workflow (locked pending authorization)")
    p_all.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_all.add_argument("--bootstrap-replicates", type=int, default=2000)

    args = parser.parse_args()
    if args.command == "verify-h1":
        cmd_verify_h1(args.output)
    elif args.command == "pilot-synthetic":
        cmd_pilot_synthetic(args.device, args.output)
    elif args.command == "run-all":
        try:
            cmd_run_all(args.device, args.bootstrap_replicates)
        except c.ContractError as exc:
            parser.exit(1, f"{exc.code.value}: {exc}\n")


if __name__ == "__main__":
    main()
