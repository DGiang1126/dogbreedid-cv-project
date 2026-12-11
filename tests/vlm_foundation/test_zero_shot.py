"""Contract, security-gate, caching, config, and scorer tests for Task 08.02."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from scripts import evaluate_vlm_zero_shot as evaluator
from scripts.evaluate_vlm_zero_shot import (
    assert_safe_data_path,
    compute_paired_comparisons,
    holm_bonferroni,
    load_vlm_experiment_config,
    mcnemar_exact,
    score_classification_cohort,
    stratified_paired_bootstrap,
    validate_ab_pair_configs,
)
from src.vlm import contracts as c
from src.vlm import evidence as e
from src.vlm.zero_shot import (
    BackendScoreOutput,
    CustomCodeApproval,
    FgClip2Backend,
    Siglip2Backend,
    TextEmbeddingCache,
    TextEmbeddingCacheKey,
    TextEmbeddingEntry,
    ZeroShotAdapter,
    verify_custom_code_snapshot,
)
from vlm_foundation import evidence_fixtures as ef, fixtures as f


class _FakeBackend:
    def __init__(self, scores: tuple[float, ...] | None = None, exc: BaseException | None = None) -> None:
        self._scores = scores if scores is not None else tuple(float(x) for x in f.TIED_SCORES)
        self._exc = exc
        self.calls = 0

    def count_untruncated_tokens(self, prompt_text: str, *, profile: c.ApprovedProfile) -> int:
        return len(prompt_text.split())

    def score_image(
        self,
        image: c.ValidatedRgb,
        prompts: tuple[str, ...],
        *,
        profile: c.ApprovedProfile,
        mapping_sha256: str,
        prompt_bank_sha256: str,
    ) -> BackendScoreOutput:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return BackendScoreOutput(scores=self._scores, score_type=c.ScoreType.LOGIT, cache_hit=False)


def test_zero_shot_adapter_contract_and_tie_break():
    artifacts = f.make_artifacts()
    profile = f.make_profile("encoder")
    run, _ = ef.make_run("E12-A", artifacts)
    req = f.make_zero_shot_request(profile, artifacts.name, eval_ref=run.eval_ref)
    adapter = ZeroShotAdapter(_FakeBackend())

    res = adapter.classify(req, profile=profile, prompts=artifacts.name)
    c.validate_zero_shot_result(res, request=req, profile=profile, prompts=artifacts.name, offline=True)
    assert res.status is c.BranchOutcome.OK
    assert res.calibrated is False
    assert res.top1_class_id == 1
    assert res.top5_class_ids == (1, 2, 0, 3, 4)


def test_zero_shot_adapter_rejects_bad_request_and_maps_faults():
    artifacts = f.make_artifacts()
    profile = f.make_profile("encoder")
    run, _ = ef.make_run("E12-A", artifacts)
    req = f.make_zero_shot_request(profile, artifacts.name, eval_ref=run.eval_ref)

    with pytest.raises(c.ContractError):
        ZeroShotAdapter(_FakeBackend()).classify(req, profile=profile, prompts=artifacts.morphology)

    for bad_scores in ((float("nan"),) * 30, (float("inf"),) * 30, (1.0,) * 29):
        res = ZeroShotAdapter(_FakeBackend(scores=bad_scores)).classify(req, profile=profile, prompts=artifacts.name)
        assert res.status is c.BranchOutcome.INVALID_OUTPUT
        assert res.top1_class_id is c.MISSING
        assert res.error.code is c.ErrorCode.INVALID_OUTPUT

    timeout_res = ZeroShotAdapter(_FakeBackend(exc=TimeoutError("t"))).classify(req, profile=profile, prompts=artifacts.name)
    assert timeout_res.status is c.BranchOutcome.TIMEOUT
    assert timeout_res.error.code is c.ErrorCode.TIMEOUT

    oom_res = ZeroShotAdapter(_FakeBackend(exc=MemoryError("oom"))).classify(req, profile=profile, prompts=artifacts.name)
    assert oom_res.status is c.BranchOutcome.RESOURCE_EXHAUSTED
    assert oom_res.error.code is c.ErrorCode.RESOURCE_EXHAUSTED


def test_fgclip2_requires_custom_code_approval_and_snapshot_hashes(tmp_path):
    artifacts = f.make_artifacts()
    profile = f.make_profile("encoder")
    req = f.make_zero_shot_request(profile, artifacts.name)
    blocked = ZeroShotAdapter(FgClip2Backend(custom_code_approval=None)).classify(
        req, profile=profile, prompts=artifacts.name, offline=False
    )
    assert blocked.status is c.BranchOutcome.UNAVAILABLE
    assert blocked.error.code is c.ErrorCode.MODEL_UNAVAILABLE

    py_a = tmp_path / "configuration_fgclip2.py"
    py_a.write_bytes(b"class Fgclip2Config: pass\n")
    sha_a = hashlib.sha256(py_a.read_bytes()).hexdigest()
    approval = CustomCodeApproval(
        approval_ref="leader-sec-01",
        model_id="qihoo360/fg-clip2-base",
        model_revision="4" * 40,
        file_sha256s={"configuration_fgclip2.py": sha_a},
    )
    verify_custom_code_snapshot(tmp_path, approval)

    extra = tmp_path / "evil.py"
    extra.write_bytes(b"import os\n")
    with pytest.raises(c.ContractError) as exc_info:
        verify_custom_code_snapshot(tmp_path, approval)
    assert exc_info.value.code is c.ErrorCode.POLICY_BLOCKED
    extra.unlink()

    py_a.write_bytes(b"class Fgclip2Config: tampered = True\n")
    with pytest.raises(c.ContractError) as exc_info2:
        verify_custom_code_snapshot(tmp_path, approval)
    assert exc_info2.value.code is c.ErrorCode.HASH_MISMATCH


def test_text_embedding_cache_hit_and_miss():
    cache = TextEmbeddingCache(max_entries=2)
    k1 = TextEmbeddingCacheKey(
        profile_id="p1", model_id="m", model_revision="r1", processor_revision="r1",
        tokenizer_revision="r1", mapping_sha256="a" * 64, prompt_bank_sha256="b" * 64,
        score_type=c.ScoreType.LOGIT, text_normalization="lowercase", prompt_token_limit=64,
        walk_type="short", device="cpu", dtype="float32",
    )
    k2 = replace(k1, prompt_bank_sha256="c" * 64)
    entry = TextEmbeddingEntry(embeddings="emb", logit_scale_exp=1.0, logit_bias=0.0, build_ms=1.0)
    _, hit1 = cache.get_or_build(k1, lambda: entry)
    _, hit2 = cache.get_or_build(k1, lambda: entry)
    _, hit3 = cache.get_or_build(k2, lambda: entry)
    assert (hit1, hit2, hit3) == (False, True, False)
    assert (cache.hits, cache.misses) == (1, 2)


def test_experiment_configs_and_ab_pair_lock():
    c12a = load_vlm_experiment_config("configs/experiments/e12a_siglip2_name.yaml")
    c12b = load_vlm_experiment_config("configs/experiments/e12b_siglip2_morphology.yaml")
    c13a = load_vlm_experiment_config("configs/experiments/e13a_fg_clip2_name.yaml")
    c13b = load_vlm_experiment_config("configs/experiments/e13b_fg_clip2_morphology.yaml")
    validate_ab_pair_configs(c12a, c12b)
    validate_ab_pair_configs(c13a, c13b)

    tampered = {**c12b, "profile": {**c12b["profile"], "dtype": "float16"}}
    with pytest.raises(c.ContractError):
        validate_ab_pair_configs(c12a, tampered)


def test_official_test_path_blocked():
    with pytest.raises(c.ContractError) as exc_info:
        assert_safe_data_path("data/splits/official_test.csv")
    assert exc_info.value.code is c.ErrorCode.POLICY_BLOCKED


@pytest.mark.parametrize("via_cli", [False, True], ids=["python", "cli"])
def test_run_all_is_blocked_before_research_side_effects(monkeypatch, capsys, via_cli):
    def unexpected_side_effect(*args, **kwargs):
        pytest.fail("run-all attempted a research side effect before the policy gate")

    with monkeypatch.context() as guard:
        for name in ("torch", "transformers", "huggingface_hub", "PIL"):
            guard.setitem(sys.modules, name, None)
        for name in ("_load_approved_h1_artifacts", "_build_split_cohort", "Siglip2Backend", "FgClip2Backend"):
            guard.setattr(evaluator, name, unexpected_side_effect)
        guard.setattr(Path, "open", unexpected_side_effect)
        guard.setattr(Path, "mkdir", unexpected_side_effect)
        guard.setattr(subprocess, "check_output", unexpected_side_effect)

        if via_cli:
            guard.setattr(sys, "argv", ["evaluate_vlm_zero_shot.py", "run-all"])
            with pytest.raises(SystemExit) as caught:
                evaluator.main()
            assert caught.value.code == 1
            output = capsys.readouterr()
            assert output.out == ""
            assert output.err.startswith(f"{c.ErrorCode.POLICY_BLOCKED.value}: ")
            message = output.err
        else:
            with pytest.raises(c.ContractError) as caught:
                evaluator.cmd_run_all("auto", 2000)
            assert caught.value.code is c.ErrorCode.POLICY_BLOCKED
            message = str(caught.value)

    assert "run-all research execution is locked" in message
    assert "approval" in message and "protocol lock" in message and "data scope" in message


class _MissingSnapshot(OSError):
    pass


@pytest.fixture
def siglip_loaders(monkeypatch):
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = Mock()
    transformers.AutoModel = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = Mock()
    errors = ModuleType("huggingface_hub.errors")
    errors.LocalEntryNotFoundError = _MissingSnapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return transformers, hub.snapshot_download


def _snapshot_dir(tmp_path, model_id, revision):
    return tmp_path / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


@pytest.mark.parametrize("backend_kwargs", [{}, {"local_files_only": True}], ids=["default", "explicit"])
def test_siglip2_loaders_are_local_only(siglip_loaders, tmp_path, backend_kwargs):
    transformers, download = siglip_loaders
    profile = f.make_profile()
    profile = replace(profile, tokenizer_revision=profile.model.processor_revision)
    processor = _snapshot_dir(tmp_path, profile.model.model_id, profile.model.processor_revision)
    model = _snapshot_dir(tmp_path, profile.model.model_id, profile.model.model_revision)
    processor.mkdir(parents=True)
    model.mkdir()
    download.side_effect = [str(processor), str(model)]
    backend = Siglip2Backend(**backend_kwargs)

    backend._ensure_processor(profile)
    backend._load_model(profile, None)

    assert [call.kwargs for call in download.call_args_list] == [
        {"repo_id": profile.model.model_id, "revision": revision, "local_files_only": True}
        for revision in (profile.model.processor_revision, profile.model.model_revision)
    ]
    transformers.AutoProcessor.from_pretrained.assert_called_once_with(
        str(processor.resolve()), local_files_only=True, trust_remote_code=False,
    )
    transformers.AutoModel.from_pretrained.assert_called_once_with(
        str(model.resolve()), local_files_only=True, trust_remote_code=False,
    )


@pytest.mark.parametrize("problem", ["missing", "wrong_revision", "wrong_repo", "nonexistent_directory"])
def test_siglip2_snapshot_resolution_does_not_fallback(siglip_loaders, tmp_path, problem):
    transformers, download = siglip_loaders
    profile = f.make_profile()
    profile = replace(profile, tokenizer_revision=profile.model.processor_revision)
    if problem == "missing":
        download.side_effect = _MissingSnapshot
    else:
        model_id = "fixture/other" if problem == "wrong_repo" else profile.model.model_id
        revision = "0" * 40 if problem == "wrong_revision" else profile.model.processor_revision
        snapshot = _snapshot_dir(tmp_path, model_id, revision)
        if problem != "nonexistent_directory":
            snapshot.mkdir(parents=True)
        download.return_value = str(snapshot)

    with pytest.raises(c.ContractError) as caught:
        Siglip2Backend()._ensure_processor(profile)
    assert caught.value.code is c.ErrorCode.MODEL_UNAVAILABLE
    download.assert_called_once_with(repo_id=profile.model.model_id, revision=profile.model.processor_revision,
                                     local_files_only=True)
    transformers.AutoProcessor.from_pretrained.assert_not_called()
    transformers.AutoModel.from_pretrained.assert_not_called()


def test_siglip2_rejects_wrong_tokenizer_revision_before_reusing_loaded_model(siglip_loaders):
    transformers, download = siglip_loaders
    profile = f.make_profile()
    assert profile.tokenizer_revision != profile.model.processor_revision
    backend = Siglip2Backend()
    backend._loaded_key = (profile.model.model_id, profile.model.model_revision, profile.model.processor_revision,
                           profile.device, profile.dtype)
    backend._processor = object()
    backend._model = object()
    for load in (backend._ensure_processor, backend._ensure_loaded):
        with pytest.raises(c.ContractError) as caught:
            load(profile)
        assert caught.value.code is c.ErrorCode.INVALID_SNAPSHOT
    download.assert_not_called()
    transformers.AutoProcessor.from_pretrained.assert_not_called()


def test_siglip2_explicit_online_mode_preserves_revision_arguments(siglip_loaders):
    transformers, download = siglip_loaders
    profile = f.make_profile()
    profile = replace(profile, tokenizer_revision=profile.model.processor_revision)
    backend = Siglip2Backend(local_files_only=False)
    backend._ensure_processor(profile)
    backend._load_model(profile, None)
    download.assert_not_called()
    transformers.AutoProcessor.from_pretrained.assert_called_once_with(
        profile.model.model_id, revision=profile.model.processor_revision, local_files_only=False,
        trust_remote_code=False,
    )
    transformers.AutoModel.from_pretrained.assert_called_once_with(
        profile.model.model_id, revision=profile.model.model_revision, local_files_only=False,
        trust_remote_code=False,
    )


def test_fgclip2_gate_blocks_before_hub_resolution(siglip_loaders):
    _, download = siglip_loaders
    with pytest.raises(c.ContractError, match="requires leader security approval") as caught:
        FgClip2Backend()._load_model(f.make_profile(), None)
    assert caught.value.code is c.ErrorCode.MODEL_UNAVAILABLE
    download.assert_not_called()


def test_cohort_scorer_and_paired_statistics():
    artifacts = f.make_artifacts()
    run, _ = ef.make_run("E12-A", artifacts)
    p_ok = ef.prediction(run, artifacts, image_id="img0", status=e.PredictionStatus.OK)
    p_fail = ef.prediction(run, artifacts, image_id="img1", status=e.PredictionStatus.FAIL)
    p_abs = ef.prediction(run, artifacts, image_id="img2", status=e.PredictionStatus.ABSTAIN)

    labels = {"img0": 1, "img1": 0, "img2": 2}
    scored = score_classification_cohort((p_ok, p_fail, p_abs), labels)
    assert scored["n_total"] == 3
    assert scored["ok_count"] == 1
    assert scored["fail_count"] == 1
    assert scored["abstain_count"] == 1
    assert scored["top1_accuracy"] == pytest.approx(1.0 / 3.0)
    assert scored["confusion_matrix_30x32"][0][30] == 1
    assert scored["confusion_matrix_30x32"][2][31] == 1

    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2.0 * (0.5 ** 10))

    holm = holm_bonferroni([0.001, None, 0.04, None, None, None, None, None], alpha=0.05)
    assert holm[0]["significant"] is True
    assert holm[1]["significant"] is False
    assert holm[2]["significant"] is False

    paired = compute_paired_comparisons({"E12-A": (p_ok, p_fail, p_abs), "E12-B": (p_ok, p_fail, p_abs)}, labels)
    assert len(paired) == 8
    assert paired[4]["pair_id"] == "E12-B_vs_E12-A"
    assert paired[4]["status"] == "OK"
    assert paired[0]["status"] == "BLOCKED"

    boot1 = stratified_paired_bootstrap((p_ok, p_fail, p_abs), (p_ok, p_fail, p_abs), labels, n_replicates=20, seed=42)
    boot2 = stratified_paired_bootstrap((p_ok, p_fail, p_abs), (p_ok, p_fail, p_abs), labels, n_replicates=20, seed=42)
    assert boot1 == boot2
    assert boot1["delta_top1"]["lower"] == 0.0


def test_zero_shot_module_import_isolation():
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import src.vlm.zero_shot; "
        "bad = {'torch','transformers','PIL','numpy','timm','gradio'} & {m.partition('.')[0] for m in sys.modules}; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", code, str(root)],
        cwd=root, capture_output=True, encoding="utf-8", timeout=15, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
