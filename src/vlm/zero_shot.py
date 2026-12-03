"""Contract 03 zero-shot VLM classification adapter, caching, and security gates.

Module top-level imports are restricted to the Python standard library and
`src.vlm` contracts so import-isolation checks pass without ML packages.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Protocol

from . import contracts as c


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomCodeApproval:
    """Explicit leader approval pinning every custom Python file by SHA-256."""

    approval_ref: str
    model_id: str
    model_revision: str
    file_sha256s: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.approval_ref.strip():
            raise c.ContractError("custom code approval_ref must not be blank", c.ErrorCode.POLICY_BLOCKED)
        for rel_path, digest in self.file_sha256s.items():
            if not rel_path.endswith(".py"):
                raise c.ContractError(f"custom code approval entry must be .py: {rel_path}", c.ErrorCode.POLICY_BLOCKED)
            c.validate_sha256(digest)


def verify_custom_code_snapshot(snapshot_dir: Path, approval: CustomCodeApproval) -> None:
    """Verify every .py file in `snapshot_dir` is approved and matches its SHA-256."""
    root = Path(snapshot_dir).resolve()
    if not root.is_dir():
        raise c.ContractError(f"snapshot directory missing: {root}", c.ErrorCode.MODEL_UNAVAILABLE)
    found_py = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*.py")
        if path.is_file()
    }
    expected_keys = set(approval.file_sha256s.keys())
    extra = sorted(set(found_py.keys()) - expected_keys)
    missing = sorted(expected_keys - set(found_py.keys()))
    if extra:
        raise c.ContractError(
            f"unapproved custom Python files in snapshot: {extra}",
            c.ErrorCode.POLICY_BLOCKED,
        )
    if missing:
        raise c.ContractError(
            f"missing approved custom Python files in snapshot: {missing}",
            c.ErrorCode.MODEL_UNAVAILABLE,
        )
    for rel_path, expected_sha in approval.file_sha256s.items():
        actual_sha = hashlib.sha256(found_py[rel_path].read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise c.ContractError(
                f"custom code SHA-256 mismatch for {rel_path}",
                c.ErrorCode.HASH_MISMATCH,
            )


@dataclass(frozen=True, slots=True)
class TextEmbeddingCacheKey:
    """Deterministic cache key for 30-class text embeddings."""

    profile_id: str
    model_id: str
    model_revision: str
    processor_revision: str
    tokenizer_revision: str | None
    mapping_sha256: str
    prompt_bank_sha256: str
    score_type: c.ScoreType
    text_normalization: str
    prompt_token_limit: int
    walk_type: str
    device: str
    dtype: str


@dataclass(frozen=True, slots=True)
class TextEmbeddingEntry:
    """Cached normalized text embeddings and logit scaling parameters."""

    embeddings: Any
    logit_scale_exp: float
    logit_bias: float
    build_ms: float


class TextEmbeddingCache:
    """Thread-safe bounded LRU cache for encoded prompt banks."""

    def __init__(self, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[TextEmbeddingCacheKey, TextEmbeddingEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_or_build(
        self,
        key: TextEmbeddingCacheKey,
        builder: Callable[[], TextEmbeddingEntry],
    ) -> tuple[TextEmbeddingEntry, bool]:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return existing, True
        entry = builder()
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return existing, True
            self._entries[key] = entry
            if len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            self.misses += 1
            return entry, False

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0


@dataclass(frozen=True, slots=True)
class BackendScoreOutput:
    """Raw 30-class scores returned by an encoder backend."""

    scores: tuple[float, ...]
    score_type: c.ScoreType
    cache_hit: bool = False


class EncoderBackend(Protocol):
    """Protocol implemented by SigLIP 2, FG-CLIP 2, or test backends."""

    def count_untruncated_tokens(self, prompt_text: str, *, profile: c.ApprovedProfile) -> int: ...

    def score_image(
        self,
        image: c.ValidatedRgb,
        prompts: tuple[str, ...],
        *,
        profile: c.ApprovedProfile,
        mapping_sha256: str,
        prompt_bank_sha256: str,
    ) -> BackendScoreOutput: ...


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
    mapping = {
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
    }
    if dtype_name not in mapping:
        raise c.ContractError(f"unsupported dtype: {dtype_name}", c.ErrorCode.INVALID_INPUT)
    return mapping[dtype_name]


def _prompt_limit(profile: c.ApprovedProfile) -> int:
    limit = profile.limits.get("prompt_token_limit")
    if type(limit) is not int or limit <= 0:
        raise c.ContractError("profile limits['prompt_token_limit'] must be a positive integer", c.ErrorCode.INVALID_SNAPSHOT)
    return limit


class _BaseHFEncoderBackend:
    """Shared lazy-loading lifecycle for HuggingFace dual-encoder models."""

    def __init__(
        self,
        *,
        score_type: c.ScoreType = c.ScoreType.LOGIT,
        text_normalization: str = "lowercase",
        walk_type: str = "short",
        local_files_only: bool = True,
        cache: TextEmbeddingCache | None = None,
    ) -> None:
        self._score_type = score_type
        self._text_normalization = text_normalization
        self._walk_type = walk_type
        self._local_files_only = local_files_only
        self._cache = cache if cache is not None else TextEmbeddingCache()
        self._lock = threading.Lock()
        self._loaded_key: tuple[str, str, str, str, str] | None = None
        self._processor: Any = None
        self._model: Any = None

    def _normalize_prompt(self, text: str) -> str:
        if self._text_normalization == "lowercase":
            return text.lower()
        return text

    def _ensure_processor(self, profile: c.ApprovedProfile) -> Any:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            profile.model.model_id,
            revision=profile.model.processor_revision,
            local_files_only=self._local_files_only,
            trust_remote_code=False,
        )

    def _load_model(self, profile: c.ApprovedProfile, torch_mod: Any) -> Any:
        raise NotImplementedError

    def _ensure_loaded(self, profile: c.ApprovedProfile) -> tuple[Any, Any]:
        key = (
            profile.model.model_id,
            profile.model.model_revision,
            profile.model.processor_revision,
            profile.device,
            profile.dtype,
        )
        with self._lock:
            if self._loaded_key == key and self._processor is not None and self._model is not None:
                return self._processor, self._model
            import torch

            processor = self._ensure_processor(profile)
            model = self._load_model(profile, torch)
            dtype = _resolve_torch_dtype(torch, profile.dtype)
            model = model.to(device=profile.device, dtype=dtype)
            model.eval()
            self._processor = processor
            self._model = model
            self._loaded_key = key
            return processor, model

    def count_untruncated_tokens(self, prompt_text: str, *, profile: c.ApprovedProfile) -> int:
        processor = self._ensure_processor(profile)
        tokenizer = processor.tokenizer
        text = self._normalize_prompt(prompt_text)
        encoded = tokenizer(text, add_special_tokens=True, padding=False, truncation=False)
        return len(encoded["input_ids"])

    def _extract_text_features(self, model: Any, text_inputs: Mapping[str, Any]) -> Any:
        raise NotImplementedError

    def _extract_image_features(self, model: Any, image_inputs: Mapping[str, Any]) -> Any:
        raise NotImplementedError

    def score_image(
        self,
        image: c.ValidatedRgb,
        prompts: tuple[str, ...],
        *,
        profile: c.ApprovedProfile,
        mapping_sha256: str,
        prompt_bank_sha256: str,
    ) -> BackendScoreOutput:
        import torch
        from PIL import Image

        processor, model = self._ensure_loaded(profile)
        limit = _prompt_limit(profile)
        cache_key = TextEmbeddingCacheKey(
            profile_id=profile.profile_id,
            model_id=profile.model.model_id,
            model_revision=profile.model.model_revision,
            processor_revision=profile.model.processor_revision,
            tokenizer_revision=profile.tokenizer_revision,
            mapping_sha256=mapping_sha256,
            prompt_bank_sha256=prompt_bank_sha256,
            score_type=self._score_type,
            text_normalization=self._text_normalization,
            prompt_token_limit=limit,
            walk_type=self._walk_type,
            device=profile.device,
            dtype=profile.dtype,
        )

        def _build_text_cache() -> TextEmbeddingEntry:
            t0 = time.perf_counter()
            normalized = [self._normalize_prompt(p) for p in prompts]
            tokenizer = processor.tokenizer
            for idx, text in enumerate(normalized):
                untruncated = tokenizer(text, add_special_tokens=True, padding=False, truncation=False)["input_ids"]
                if len(untruncated) > limit:
                    raise c.ContractError(
                        f"prompt {idx} exceeded token limit ({len(untruncated)} > {limit})",
                        c.ErrorCode.TOKEN_TRUNCATION,
                    )
            text_inputs = tokenizer(
                normalized,
                padding="max_length",
                max_length=limit,
                truncation=False,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(profile.device) for k, v in text_inputs.items()}
            with torch.inference_mode():
                txt_feat = self._extract_text_features(model, text_inputs)
                txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
                scale_exp = float(model.logit_scale.exp().detach().cpu().item()) if hasattr(model, "logit_scale") else 1.0
                bias = float(model.logit_bias.detach().cpu().item()) if hasattr(model, "logit_bias") else 0.0
            if profile.device.startswith("cuda"):
                torch.cuda.synchronize()
            return TextEmbeddingEntry(
                embeddings=txt_feat,
                logit_scale_exp=scale_exp,
                logit_bias=bias,
                build_ms=(time.perf_counter() - t0) * 1000.0,
            )

        text_entry, cache_hit = self._cache.get_or_build(cache_key, _build_text_cache)
        pil_img = Image.frombytes("RGB", (image.width, image.height), image.pixels)
        img_inputs = processor(images=pil_img, return_tensors="pt")
        dtype = _resolve_torch_dtype(torch, profile.dtype)
        moved_inputs = {}
        for k, v in img_inputs.items():
            if hasattr(v, "to"):
                if v.is_floating_point():
                    moved_inputs[k] = v.to(device=profile.device, dtype=dtype)
                else:
                    moved_inputs[k] = v.to(device=profile.device)
            else:
                moved_inputs[k] = v

        with torch.inference_mode():
            img_feat = self._extract_image_features(model, moved_inputs)
            img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
            cos_sim = (img_feat @ text_entry.embeddings.T).squeeze(0)
            if self._score_type is c.ScoreType.COSINE_SIMILARITY:
                raw_scores = cos_sim
            else:
                raw_scores = cos_sim * text_entry.logit_scale_exp + text_entry.logit_bias
            scores_list = [float(x) for x in raw_scores.detach().float().cpu().tolist()]

        return BackendScoreOutput(
            scores=tuple(scores_list),
            score_type=self._score_type,
            cache_hit=cache_hit,
        )


class Siglip2Backend(_BaseHFEncoderBackend):
    """Native SigLIP 2 backend, local-only by default and without remote code."""

    @staticmethod
    def _check_tokenizer_revision(profile: c.ApprovedProfile) -> None:
        if profile.tokenizer_revision not in (None, profile.model.processor_revision):
            raise c.ContractError(
                "SigLIP 2 loads its tokenizer from the pinned processor snapshot",
                c.ErrorCode.INVALID_SNAPSHOT,
            )

    def _pretrained_source(self, model_id: str, revision: str) -> tuple[str, dict[str, str]]:
        if not self._local_files_only:
            return model_id, {"revision": revision}

        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            snapshot = Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=True)).resolve()
        except LocalEntryNotFoundError as exc:
            raise c.ContractError("Pinned SigLIP 2 snapshot is missing from the local cache",
                                  c.ErrorCode.MODEL_UNAVAILABLE) from exc
        expected = ("models--" + model_id.replace("/", "--"), "snapshots", revision)
        if snapshot.parts[-3:] != expected or not snapshot.is_dir():
            raise c.ContractError("SigLIP 2 cache did not resolve the exact pinned snapshot",
                                  c.ErrorCode.MODEL_UNAVAILABLE)
        # Some tokenizer loaders query Hub metadata for a repo ID even when
        # local_files_only is set. A concrete directory avoids that path.
        return str(snapshot), {}

    def _ensure_loaded(self, profile: c.ApprovedProfile) -> tuple[Any, Any]:
        self._check_tokenizer_revision(profile)
        return super()._ensure_loaded(profile)

    def _ensure_processor(self, profile: c.ApprovedProfile) -> Any:
        self._check_tokenizer_revision(profile)
        source, options = self._pretrained_source(profile.model.model_id, profile.model.processor_revision)
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            source, **options, local_files_only=self._local_files_only, trust_remote_code=False,
        )

    def _load_model(self, profile: c.ApprovedProfile, torch_mod: Any) -> Any:
        source, options = self._pretrained_source(profile.model.model_id, profile.model.model_revision)
        from transformers import AutoModel

        return AutoModel.from_pretrained(
            source, **options, local_files_only=self._local_files_only, trust_remote_code=False,
        )

    def _extract_text_features(self, model: Any, text_inputs: Mapping[str, Any]) -> Any:
        out = model.get_text_features(**text_inputs)
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def _extract_image_features(self, model: Any, image_inputs: Mapping[str, Any]) -> Any:
        out = model.get_image_features(**image_inputs)
        return out.pooler_output if hasattr(out, "pooler_output") else out


class FgClip2Backend(_BaseHFEncoderBackend):
    """FG-CLIP 2 backend enforcing explicit CustomCodeApproval before loading."""

    def __init__(
        self,
        *,
        custom_code_approval: CustomCodeApproval | None = None,
        score_type: c.ScoreType = c.ScoreType.LOGIT,
        text_normalization: str = "lowercase",
        walk_type: str = "short",
        local_files_only: bool = True,
        cache: TextEmbeddingCache | None = None,
    ) -> None:
        super().__init__(
            score_type=score_type,
            text_normalization=text_normalization,
            walk_type=walk_type,
            local_files_only=local_files_only,
            cache=cache,
        )
        self._custom_code_approval = custom_code_approval

    def _load_model(self, profile: c.ApprovedProfile, torch_mod: Any) -> Any:
        if self._custom_code_approval is None:
            raise c.ContractError(
                "FG-CLIP 2 custom code execution requires leader security approval",
                c.ErrorCode.MODEL_UNAVAILABLE,
            )
        if (
            self._custom_code_approval.model_id != profile.model.model_id
            or self._custom_code_approval.model_revision != profile.model.model_revision
        ):
            raise c.ContractError(
                "FG-CLIP 2 custom code approval does not match profile model/revision",
                c.ErrorCode.POLICY_BLOCKED,
            )
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM

        snapshot_dir = Path(
            snapshot_download(
                profile.model.model_id,
                revision=profile.model.model_revision,
                local_files_only=self._local_files_only,
            )
        )
        verify_custom_code_snapshot(snapshot_dir, self._custom_code_approval)
        return AutoModelForCausalLM.from_pretrained(
            str(snapshot_dir),
            local_files_only=True,
            trust_remote_code=True,
        )

    def _extract_text_features(self, model: Any, text_inputs: Mapping[str, Any]) -> Any:
        import torch

        input_ids = text_inputs["input_ids"]
        seq_len = input_ids.shape[-1]
        pos_ids = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(input_ids.shape[0], -1)
        )
        return model.get_text_features(**text_inputs, position_ids=pos_ids, walk_type=self._walk_type)

    def _extract_image_features(self, model: Any, image_inputs: Mapping[str, Any]) -> Any:
        return model.get_image_features(
            pixel_values=image_inputs["pixel_values"],
            pixel_attention_mask=image_inputs.get("pixel_attention_mask"),
            spatial_shapes=image_inputs.get("spatial_shapes"),
        )


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    return "outofmemory" in name or "oom" in name


class ZeroShotAdapter:
    """Contract 03 ZeroShotClassifier adapter with deterministic ranking and error mapping."""

    def __init__(
        self,
        backend: EncoderBackend,
        *,
        audit: c.PromptTokenAudit | None = None,
    ) -> None:
        self._backend = backend
        self._audit = audit

    def classify(
        self,
        request: c.ZeroShotRequest,
        *,
        profile: c.ApprovedProfile,
        prompts: c.PromptSnapshot,
        offline: bool | None = None,
    ) -> c.ZeroShotResult:
        is_offline = (request.eval_ref is not c.MISSING) if offline is None else offline
        c.validate_zero_shot_request(request, profile=profile, prompts=prompts, offline=is_offline)
        if self._audit is not None:
            c.validate_prompt_token_audit(self._audit, bank=prompts, profile=profile)

        prompt_texts = tuple(entry.prompt_text for entry in prompts.data.entries)
        t0 = time.perf_counter()
        try:
            output = self._backend.score_image(
                request.image,
                prompt_texts,
                profile=profile,
                mapping_sha256=request.mapping_sha256,
                prompt_bank_sha256=request.prompt_bank_sha256,
            )
            scores = tuple(float(x) for x in output.scores)
            if len(scores) != len(c.CLASS_IDS) or not all(math.isfinite(x) for x in scores):
                raise c.ContractError("encoder returned non-finite or incomplete scores", c.ErrorCode.INVALID_OUTPUT)
            ranked = c.rank_scores(scores)
            latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            result = c.ZeroShotResult(
                status=c.BranchOutcome.OK,
                image_digest=request.image_digest,
                profile_id=profile.profile_id,
                model=profile.model,
                latency_ms=latency_ms,
                eval_ref=request.eval_ref,
                mapping_sha256=request.mapping_sha256,
                prompt_bank_sha256=request.prompt_bank_sha256,
                calibrated=False,
                score_type=output.score_type,
                scores=scores,
                top1_class_id=ranked[0],
                top5_class_ids=ranked[:5],
            )
            c.validate_zero_shot_result(result, request=request, profile=profile, prompts=prompts, offline=is_offline)
            return result
        except TimeoutError:
            latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            return c.ZeroShotResult(
                status=c.BranchOutcome.TIMEOUT,
                image_digest=request.image_digest,
                profile_id=profile.profile_id,
                model=profile.model,
                latency_ms=latency_ms,
                eval_ref=request.eval_ref,
                mapping_sha256=request.mapping_sha256,
                prompt_bank_sha256=request.prompt_bank_sha256,
                calibrated=False,
                error=c.ErrorInfo(
                    code=c.ErrorCode.TIMEOUT,
                    message_vi="Hết thời gian xử lý bộ phân loại zero-shot.",
                    retryable=True,
                ),
            )
        except Exception as exc:
            latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            if _is_oom_error(exc):
                outcome = c.BranchOutcome.RESOURCE_EXHAUSTED
                code = c.ErrorCode.RESOURCE_EXHAUSTED
                msg = "Không đủ bộ nhớ hoặc VRAM cho bộ phân loại zero-shot."
            elif isinstance(exc, c.ContractError) and exc.code in {
                c.ErrorCode.MODEL_UNAVAILABLE,
                c.ErrorCode.POLICY_BLOCKED,
                c.ErrorCode.TOKEN_TRUNCATION,
            }:
                outcome = c.BranchOutcome.UNAVAILABLE
                code = exc.code
                msg = "Bộ phân loại zero-shot hiện chưa sẵn sàng hoặc bị chặn theo chính sách."
            elif isinstance(exc, c.ContractError) and exc.code is c.ErrorCode.INVALID_OUTPUT:
                outcome = c.BranchOutcome.INVALID_OUTPUT
                code = c.ErrorCode.INVALID_OUTPUT
                msg = "Đầu ra điểm số từ bộ phân loại zero-shot không hợp lệ."
            else:
                outcome = c.BranchOutcome.UNAVAILABLE
                code = c.ErrorCode.MODEL_UNAVAILABLE
                msg = "Không thể thực thi bộ phân loại zero-shot."
            return c.ZeroShotResult(
                status=outcome,
                image_digest=request.image_digest,
                profile_id=profile.profile_id,
                model=profile.model,
                latency_ms=latency_ms,
                eval_ref=request.eval_ref,
                mapping_sha256=request.mapping_sha256,
                prompt_bank_sha256=request.prompt_bank_sha256,
                calibrated=False,
                error=c.ErrorInfo(code=code, message_vi=msg, retryable=False),
            )
