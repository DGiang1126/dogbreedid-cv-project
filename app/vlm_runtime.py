"""Development composition for the existing CNN, SigLIP 2 and Qwen adapters.

The server supplies its InferenceService, checkout and optional Qwen snapshot
directory. UI callbacks own session handles and supply bounded upload bytes.
start() runs queued VLM work on a separate thread. No model loads on import or
construction and the original Gradio application keeps its own entry point.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from types import MappingProxyType
from typing import TYPE_CHECKING

from app import vlm_integration as integration
from app.vlm_lookup import ProductLookup, is_observation_question
from src.vlm import contracts as c
from src.vlm.assistant import AssistantAdapter, AssistantLimits, BackendFailure
from src.vlm.assistant_knowledge import (
    PUBLISHED_KB_V1_MANIFEST_SHA256,
    PUBLISHED_KB_V1_SHA256,
    AssistantKnowledgeClient,
    load_assistant_knowledge,
)
from src.vlm.knowledge_base import load_prompt_bank
from src.vlm.qwen_backend import QWEN_MODEL, QWEN_REVISION, QwenLocalBackend, qwen_config_sha256
from src.vlm.zero_shot import Siglip2Backend, TextEmbeddingCache, ZeroShotAdapter

if TYPE_CHECKING:
    from PIL.Image import Image

    from app.inference_service import InferenceService


_DEVICE = "cuda:0"
_MIB = 1024**2
_SIGLIP_MIN_FREE_MIB = 2500
_QWEN_MIN_FREE_MIB = 5500
_CNN_RESERVE_MIB = 1024
_SIGLIP_TIMEOUT_MS = 30_000
_MAPPING_SHA256 = "d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c"
_NAME_BANK_SHA256 = "c1bdfde5f1e809a3dcb55f0c0eaeceb8c612c7f57c6761c9def12a2e57174c30"
_SIGLIP_CONFIG_SHA256 = "629f9327b7176fd905ffa8dd9acbc976ded6ee90d4503ad8a58c51dfe84aa9ce"
_QWEN_CONFIG_SHA256 = "cd2c4c6c6a47c812356cb110e92c85d31d5f0e72f3e080f372b025ad4eb5b531"
_LOG = logging.getLogger(__name__)

# Persistent backend faults require operator restart. Free-memory admission
# failures before a model load are transient and do not fault the backend.
_BACKEND_FAULTS = frozenset({
    c.ErrorCode.RESOURCE_EXHAUSTED, c.ErrorCode.MODEL_UNAVAILABLE,
    c.ErrorCode.HASH_MISMATCH, c.ErrorCode.INVALID_SNAPSHOT,
})


def _read_asset(root: Path, relative: str) -> bytes:
    path = root / relative
    resolved = path.resolve(strict=True)
    if resolved != path or not resolved.is_file() or path.is_symlink():
        raise c.ContractError("development asset must be inside the trusted checkout", c.ErrorCode.INVALID_SNAPSHOT)
    return resolved.read_bytes()


def _load_comparison(root: Path, mapping: c.CanonicalMapping, adapters: _NativeAdapters) -> integration.ComparisonBinding:
    import yaml

    raw = _read_asset(root, "configs/experiments/e12a_siglip2_name.yaml").replace(b"\r\n", b"\n")
    c.verify_sha256(raw, _SIGLIP_CONFIG_SHA256)
    fields = yaml.safe_load(raw)["profile"]
    profile = c.ApprovedProfile(
        profile_id=fields["profile_id"], config_sha256=_SIGLIP_CONFIG_SHA256, device=_DEVICE,
        dtype=fields["dtype"], limits={"prompt_token_limit": fields["prompt_token_limit"]},
        model=c.ModelRef(
            model_id=fields["model_id"], model_revision=fields["model_revision"],
            processor_revision=fields["processor_revision"],
        ),
        tokenizer_revision=fields["tokenizer_revision"], approval_ref="development-integration",
    )
    prompts = load_prompt_bank(
        _read_asset(root, "data/knowledge/vlm/name_prompt_bank.json"),
        mapping=mapping, expected_sha256=_NAME_BANK_SHA256,
    )
    if prompts.data.bank_version != "name-1" or prompts.data.prompt_type is not c.PromptType.NAME:
        raise c.ContractError("unexpected SigLIP prompt bank", c.ErrorCode.INVALID_SNAPSHOT)
    return integration.ComparisonBinding(profile, prompts, adapters, timeout_ms=_SIGLIP_TIMEOUT_MS)


def _load_assistant(
    root: Path, mapping: c.CanonicalMapping, adapters: _NativeAdapters,
) -> tuple[integration.AssistantBinding, ProductLookup]:
    config = c.decode_json(_read_asset(root, "configs/experiments/e14_pilot40.json"))
    limits = AssistantLimits(**config["limits"])
    if (
        qwen_config_sha256(limits) != _QWEN_CONFIG_SHA256 or config["profile_config_sha256"] != _QWEN_CONFIG_SHA256
        or config["model_id"] != QWEN_MODEL.model_id or config["model_revision"] != QWEN_REVISION
        or config["device"] != _DEVICE or config["dtype"] != "bfloat16"
        or type(config["batch_size"]) is not int or config["batch_size"] != 1
        or config["mapping_sha256"] != mapping.mapping_sha256 or config["kb_sha256"] != PUBLISHED_KB_V1_SHA256
        or config["kb_manifest_sha256"] != PUBLISHED_KB_V1_MANIFEST_SHA256
    ):
        raise c.ContractError("Qwen or KB development pins differ", c.ErrorCode.HASH_MISMATCH)

    profile = c.ApprovedProfile(
        profile_id="qwen3vl-e14-single-pass-v8", model=QWEN_MODEL, tokenizer_revision=QWEN_REVISION,
        config_sha256=_QWEN_CONFIG_SHA256, limits=limits.as_dict(), device=_DEVICE, dtype="bfloat16",
        approval_ref="development-integration",
    )
    release = load_assistant_knowledge(root, expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)
    if release.mapping != mapping:
        raise c.ContractError("assistant mapping differs from CNN mapping", c.ErrorCode.MAPPING_MISMATCH)
    knowledge = AssistantKnowledgeClient(release, trusted_profile=profile, tokenizer=adapters)
    adapters.assistant_profile = profile
    adapters.citation_sources = MappingProxyType({
        source.source_id: source for source in release.knowledge.data.sources
        if source.source_id in release.reviewed_sources
    })

    def adapter(scope):
        return AssistantAdapter(adapters, trusted_profile=profile, scope=scope)

    return integration.AssistantBinding(profile, knowledge, adapter), ProductLookup(release)


def _check_gpu(branch: c.Branch, cnn_reserve_mib: int) -> None:
    # Both development profiles share logical device 0. The pinned Qwen
    # backend also checks its exact native package versions and load threshold.
    import torch

    if not torch.cuda.is_available():
        raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
    torch.cuda.set_device(0)
    if branch is c.Branch.ASSISTANT and (
        torch.version.cuda != "12.8" or torch.cuda.get_device_capability(0)[0] < 8
        or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
    floor_mib = _QWEN_MIN_FREE_MIB if branch is c.Branch.ASSISTANT else _SIGLIP_MIN_FREE_MIB
    free_bytes, _ = torch.cuda.mem_get_info(0)
    if free_bytes < (floor_mib + cnn_reserve_mib) * _MIB:
        raise BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False)


class _NativeAdapters:
    """One resident optional model. Only the controller's worker calls these methods."""

    tokenizer_revision = QWEN_REVISION

    def __init__(self, qwen_model_dir: Path | None, cnn_reserve_mib: int) -> None:
        self.assistant_profile: c.ApprovedProfile | None = None
        self.citation_sources: Mapping[str, c.SourceRecord] = MappingProxyType({})
        self._qwen_model_dir = qwen_model_dir
        self._cnn_reserve_mib = cnn_reserve_mib
        self._comparison: ZeroShotAdapter | None = None
        self._qwen: QwenLocalBackend | None = None
        self._qwen_loaded = False
        self._faulted: set[c.Branch] = set()

    def close(self) -> None:
        had_comparison = self._comparison is not None
        self._comparison = None
        qwen, self._qwen = self._qwen, None
        self._qwen_loaded = False
        try:
            if qwen is not None:
                qwen.close()
            if had_comparison:
                gc.collect()
                # Qwen's close performs its own allocator cleanup. CNN retains its tensors.
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        except Exception:
            _LOG.warning("Optional VLM worker cleanup failed")

    def _quarantine(self, branch: c.Branch) -> None:
        self._faulted.add(branch)
        self.close()

    def _require_healthy(self, branch: c.Branch) -> None:
        if branch in self._faulted:
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)

    def classify(self, request, *, profile, prompts):
        branch = c.Branch.COMPARISON
        self._require_healthy(branch)
        if self._comparison is None:
            self.close()
            _check_gpu(branch, self._cnn_reserve_mib)
            self._comparison = ZeroShotAdapter(Siglip2Backend(
                score_type=c.ScoreType.LOGIT, text_normalization="lowercase",
                local_files_only=True, cache=TextEmbeddingCache(),
            ))
        result = self._comparison.classify(request, profile=profile, prompts=prompts, offline=False)
        if result.status is not c.BranchOutcome.OK and result.error.code in _BACKEND_FAULTS:
            self._quarantine(branch)
        return result

    def _assistant(self) -> QwenLocalBackend:
        branch = c.Branch.ASSISTANT
        self._require_healthy(branch)
        if self._qwen is None:
            if self._qwen_model_dir is None or self.assistant_profile is None:
                raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
            self.close()
            _check_gpu(branch, self._cnn_reserve_mib)
            self._qwen = QwenLocalBackend(self._qwen_model_dir, trusted_profile=self.assistant_profile)
        return self._qwen

    def count_context_tokens(self, context: str) -> int:
        backend = self._assistant()
        try:
            return backend.count_context_tokens(context)
        except BackendFailure as exc:
            if exc.code in _BACKEND_FAULTS:
                self._quarantine(c.Branch.ASSISTANT)
            raise

    def prepare(self, request, prompt, *, profile, limits):
        backend = self._assistant()
        try:
            return backend.prepare(request, prompt, profile=profile, limits=limits)
        except BackendFailure as exc:
            if exc.code in _BACKEND_FAULTS:
                self._quarantine(c.Branch.ASSISTANT)
            raise

    def generate(self, prepared, *, profile, limits):
        backend = self._assistant()
        if not self._qwen_loaded:
            # Retrieval can initialize the tokenizer early. Check the budget
            # again before the first weight load after that CPU-side work.
            _check_gpu(c.Branch.ASSISTANT, self._cnn_reserve_mib)
        try:
            reply = backend.generate(prepared, profile=profile, limits=limits)
        except BackendFailure as exc:
            if exc.code in _BACKEND_FAULTS:
                self._quarantine(c.Branch.ASSISTANT)
            elif exc.dispatched:
                self._qwen_loaded = True
            raise
        self._qwen_loaded = True
        return reply


@dataclass(frozen=True, slots=True)
class CNNPrediction:
    """Server-internal CNN response. Preserve the baseline prediction dictionary."""

    revision: int
    prediction: dict


@dataclass(frozen=True, slots=True)
class CNNPreview:
    revision: int
    original: Image
    preprocessed: Image


@dataclass(frozen=True, slots=True)
class CNNExplanation:
    revision: int
    image: Image


def _pil_rgb(image: c.ValidatedRgb) -> Image:
    from PIL import Image

    return Image.frombytes("RGB", (image.width, image.height), image.pixels)


class NativeRuntime:
    """Bind server callbacks and one shared VLM worker without changing Gradio V1."""

    def __init__(
        self, cnn: InferenceService, controller: integration.IntegrationController,
        mapping: c.CanonicalMapping, adapters: _NativeAdapters,
    ) -> None:
        self._cnn = cnn
        self._controller = controller
        self._mapping = mapping
        self._adapters = adapters
        self._lock = Lock()
        self._wakeup = Event()
        self._stopping = Event()
        self._worker: Thread | None = None
        self._sessions: set[integration.SessionHandle] = set()

    def start(self) -> None:
        with self._lock:
            self._require_open()
            if self._worker is None:
                worker = Thread(target=self._work, name="dogbreedid-vlm-cuda0", daemon=True)
                worker.start()
                self._worker = worker

    def _work(self) -> None:
        try:
            while not self._stopping.is_set():
                self._wakeup.wait()
                self._wakeup.clear()
                while not self._stopping.is_set() and self._controller.run_next(_DEVICE) is not None:
                    pass
        finally:
            self._adapters.close()

    def shutdown(self, timeout: float | None = None) -> bool:
        """Invalidate sessions and join the worker. False means it still owns the device."""
        with self._lock:
            if not self._stopping.is_set():
                self._stopping.set()
                for session in self._sessions:
                    self._controller.close_session(session)
                self._sessions.clear()
                self._wakeup.set()
            worker = self._worker
        if worker is None:
            return True
        worker.join(timeout)
        return not worker.is_alive()

    def _require_open(self) -> None:
        if self._stopping.is_set():
            raise RuntimeError("VLM runtime is closed")

    def create_session(self) -> integration.SessionHandle:
        with self._lock:
            self._require_open()
            session = self._controller.create_session()
            self._sessions.add(session)
            return session

    def close_session(self, session: integration.SessionHandle) -> None:
        with self._lock:
            self._sessions.discard(session)
            self._controller.close_session(session)

    def set_image(self, session: integration.SessionHandle, raw: bytes) -> bool:
        return self._controller.set_image(session, raw)

    def set_mode(self, session: integration.SessionHandle, mode: c.CNNMode) -> None:
        self._controller.set_mode(session, mode)

    def clear(self, session: integration.SessionHandle) -> None:
        self._controller.clear(session)

    def view(self, session: integration.SessionHandle) -> integration.IntegrationView:
        return self._controller.view(session)

    def is_current(self, session: integration.SessionHandle, revision: int) -> bool:
        return self._controller.is_current(session, revision)

    def request_comparison(self, session: integration.SessionHandle) -> c.BranchState:
        with self._lock:
            self._require_open()
            state = self._controller.request_comparison(session)
            if state.status is c.RuntimeStatus.PENDING:
                self._wakeup.set()
            return state

    def ask_assistant(self, session: integration.SessionHandle, question: str | None = None) -> c.BranchState:
        with self._lock:
            self._require_open()
            state = self._controller.ask_assistant(session, question)
            if state.status is c.RuntimeStatus.PENDING:
                self._wakeup.set()
            return state

    @property
    def citation_sources(self) -> Mapping[str, c.SourceRecord]:
        return self._adapters.citation_sources

    @property
    def canonical_names(self) -> Mapping[int, str]:
        return self._mapping.names

    def preview(self, session: integration.SessionHandle, revision: int) -> CNNPreview | None:
        selected = self._controller.cnn_preview_input(session)
        if selected is None or selected[1] != revision:
            return None
        ticket, _ = selected
        original = _pil_rgb(ticket.image)
        prepared = self._cnn.preview(original, ticket.mode.value)
        return CNNPreview(revision, original, prepared) if self.is_current(session, revision) else None

    def begin_prediction(self, session: integration.SessionHandle) -> integration.CNNInput:
        return self._controller.begin_cnn(session)

    def predict(
        self, session: integration.SessionHandle, *, ticket: integration.CNNInput | None = None,
    ) -> CNNPrediction | None:
        if ticket is None:
            ticket = self.begin_prediction(session)
        elif not self._controller.owns_cnn_ticket(session, ticket):
            return None
        digest, mode = ticket.image.image_digest, ticket.mode.value
        try:
            prediction = self._cnn.predict_image(_pil_rgb(ticket.image), digest, mode)
            self._validate_prediction(prediction, digest, mode)
        except Exception:
            if self._controller.complete_cnn(session, ticket, None):
                raise
            return None
        revision = self._controller.publish_cnn_result(session, ticket, prediction)
        return None if revision is None else CNNPrediction(revision, prediction)

    def _validate_prediction(self, prediction: dict, digest: str, mode: str) -> None:
        if not isinstance(prediction, dict):
            raise c.ContractError("CNN prediction must be a dictionary", c.ErrorCode.INVALID_OUTPUT)
        if prediction.get("image_digest") != digest:
            raise c.ContractError("CNN prediction digest mismatch", c.ErrorCode.HASH_MISMATCH)
        if prediction.get("mode") != mode:
            raise c.ContractError("CNN prediction mode mismatch", c.ErrorCode.INVALID_OUTPUT)
        try:
            status = c.CNNStatus(prediction.get("status"))
        except ValueError as exc:
            raise c.ContractError("invalid CNN decision status", c.ErrorCode.INVALID_OUTPUT) from exc
        ood = prediction.get("ood")
        if (prediction.get("accepted") is not (status is c.CNNStatus.ACCEPT)
                or not isinstance(ood, Mapping) or ood.get("is_ood") is not (status is c.CNNStatus.OOD_REJECT)):
            raise c.ContractError("inconsistent CNN decision fields", c.ErrorCode.INVALID_OUTPUT)
        if status is c.CNNStatus.OOD_REJECT:
            if prediction.keys() & {"class_id", "name", "confidence", "top5"}:
                raise c.ContractError("OOD reply exposed CNN ranking", c.ErrorCode.INVALID_OUTPUT)
        else:
            class_id = c.validate_class_id(prediction.get("class_id"))
            if self._mapping.names[class_id] != prediction.get("name"):
                raise c.ContractError("CNN class ID and canonical name differ", c.ErrorCode.MAPPING_MISMATCH)

    def explain(self, session: integration.SessionHandle, *, expected_revision: int | None = None) -> CNNExplanation | None:
        """Use only the current CNN decision and RGB buffer for Grad-CAM."""
        ticket, decision, revision = self._controller.cnn_explanation_input(session)
        if expected_revision is not None and revision != expected_revision:
            return None
        digest, mode = ticket.image.image_digest, ticket.mode.value
        prediction = {"status": decision.status.value, "mode": mode, "image_digest": digest}
        if decision.class_id is not None:
            prediction["class_id"] = decision.class_id
        try:
            image = self._cnn.explain_image(_pil_rgb(ticket.image), digest, prediction, mode)
        except Exception:
            if self.is_current(session, revision):
                raise
            return None
        return CNNExplanation(revision, image) if self.is_current(session, revision) else None


def create_native_runtime(
    cnn: InferenceService, *, repository_root: str | Path | None = None,
    enable_comparison: bool = True, qwen_model_dir: str | Path | None = None, queue_limit: int = 2,
) -> NativeRuntime:
    """Use only server-configured paths. Failed optional configuration leaves CNN usable."""
    root = Path(cnn.root if repository_root is None else repository_root).resolve(strict=True)
    mapping = c.decode_canonical_mapping(
        _read_asset(root, "data/metadata/class_mapping.json"), expected_sha256=_MAPPING_SHA256,
    )
    if tuple(cnn.names) != tuple(mapping.names[class_id] for class_id in c.CLASS_IDS):
        raise c.ContractError("CNN class order differs from canonical mapping", c.ErrorCode.MAPPING_MISMATCH)

    reserve = _CNN_RESERVE_MIB if str(cnn.device) in ("cuda", _DEVICE) else 0
    adapters = _NativeAdapters(Path(qwen_model_dir) if qwen_model_dir is not None else None, reserve)
    comparison = assistant = lookup = None
    if enable_comparison:
        try:
            comparison = _load_comparison(root, mapping, adapters)
        except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
            _LOG.warning("SigLIP 2 development binding unavailable (%s)", type(exc).__name__)
    if qwen_model_dir is not None:
        try:
            assistant, lookup = _load_assistant(root, mapping, adapters)
        except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
            _LOG.warning("Qwen development binding unavailable (%s)", type(exc).__name__)
    intents = {"lookup_intent": lookup} if lookup is not None else {}
    controller = integration.IntegrationController(
        mapping=mapping, comparison=comparison, assistant=assistant, queue_limit=queue_limit,
        observation_intent=is_observation_question, **intents,
    )
    return NativeRuntime(cnn, controller, mapping, adapters)
