"""Optional native Qwen3-VL backend for the Task 08.03 pilot proposal.

No ML packages are imported until explicitly used. Only the reviewed public
snapshot is accepted; this module never downloads code, models, or inputs.
The caller still owns approval, inference scope, and E15 admission.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from time import perf_counter
from types import MappingProxyType

from . import contracts as c
from .assistant import (
    AssistantLimits,
    BackendFailure,
    GenerationReply,
    InputEvidence,
    KB_HEADER,
    PreparedCall,
    PromptPlan,
    build_prompt,
    prompt_template_spec,
)
from .structured_output import GRAMMAR_DEPENDENCIES, PARSER_ENV, grammar_spec, output_schema


QWEN_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
QWEN_MODEL = c.ModelRef(
    model_id="Qwen/Qwen3-VL-2B-Instruct",
    model_revision=QWEN_REVISION,
    processor_revision=QWEN_REVISION,
)
QWEN_FILE_PINS = MappingProxyType({
    "config.json": "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b",
    "generation_config.json": "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
    "chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    "tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "README.md": "5fc5be1ca9a3910399bd6239ee5086ab5d82a2a59c5d2b00e887a8835cc110e4",
    "model.safetensors": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0",
})

# These are the locally verified proposal versions, not a formal lock.
NATIVE_VERSIONS = MappingProxyType({
    "torch": "2.9.1+cu128",
    "torchvision": "0.24.1+cu128",
    "transformers": "4.57.3",
    "accelerate": "1.12.0",
    "safetensors": "0.8.0",
    "tokenizers": "0.22.2",
    "Pillow": "13.0.0",
    **GRAMMAR_DEPENDENCIES,
})
_MIN_FREE_MIB = 5500
_START = "<|im_start|>"
_END = "<|im_end|>"
_BACKEND_VERSION = "qwen-local-v4-native-json-grammar-unicode-proposal"


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def qwen_config_sha256(limits: AssistantLimits) -> str:
    """Digest for a proposed profile; it is not proof of leader approval."""
    if type(limits) is not AssistantLimits:
        raise c.ContractError("assistant limits required")
    spec = {
        "backend_version": _BACKEND_VERSION,
        "prompt_template": prompt_template_spec(),
        "model": c.decode_json(c.encode_record(QWEN_MODEL)),
        "tokenizer_revision": QWEN_REVISION,
        "artifact_sha256": dict(QWEN_FILE_PINS),
        "native_versions": dict(NATIVE_VERSIONS),
        "device": "cuda:0",
        "dtype": "bfloat16",
        "attention": "sdpa",
        "generation": {"do_sample": False, "use_model_defaults": False, "batch": 1},
        "generation_output_grammar": grammar_spec(),
        "min_free_mib_at_load": _MIN_FREE_MIB,
        "limits": limits.as_dict(),
    }
    return hashlib.sha256(_json_bytes(spec)).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_qwen_snapshot(model_dir: Path) -> Path:
    """Verify the exact, local, regular-file snapshot before any native load."""
    try:
        root = model_dir.resolve(strict=True)
        if not root.is_dir() or {entry.name for entry in root.iterdir()} != set(QWEN_FILE_PINS):
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
        for name, expected in QWEN_FILE_PINS.items():
            path = root / name
            if not path.is_file() or path.is_symlink() or _hash_file(path) != expected:
                raise BackendFailure(c.ErrorCode.HASH_MISMATCH, dispatched=False)
        for name in ("config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer_config.json"):
            config = c.decode_json((root / name).read_bytes())
            if type(config) is not dict or "auto_map" in config:
                raise BackendFailure(c.ErrorCode.INVALID_SNAPSHOT, dispatched=False)
        return root
    except BackendFailure:
        raise
    except (OSError, c.ContractError) as exc:
        raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False) from exc


@dataclass(frozen=True, slots=True)
class _NativePrepared:
    owner: object
    inputs: object
    evidence: InputEvidence
    operation: c.Operation
    allowed_source_ids: tuple[str, ...]


class QwenLocalBackend:
    """Reusable, lazy, single-device worker; no automatic model/device fallback."""

    def __init__(self, model_dir: str | Path, *, trusted_profile: c.ApprovedProfile) -> None:
        self._profile = trusted_profile
        self._limits = AssistantLimits.from_profile(trusted_profile)
        if (
            trusted_profile.model != QWEN_MODEL
            or trusted_profile.tokenizer_revision != QWEN_REVISION
            or trusted_profile.device != "cuda:0"
            or trusted_profile.dtype != "bfloat16"
            or trusted_profile.config_sha256 != qwen_config_sha256(self._limits)
        ):
            raise c.ContractError("Qwen backend profile does not match its pinned proposal", c.ErrorCode.HASH_MISMATCH)
        self._model_dir = Path(model_dir)
        self._lock = RLock()
        self._owner = object()
        self._processor = None
        self._model = None
        self._torch = None
        self._root: Path | None = None
        self._grammar_tokenizer_data = None
        self._faulted = False
        self._closed = False

    @property
    def tokenizer_revision(self) -> str:
        return QWEN_REVISION

    def _check_profile(self, profile: c.ApprovedProfile, limits: AssistantLimits) -> None:
        if profile != self._profile or limits != self._limits:
            raise BackendFailure(c.ErrorCode.HASH_MISMATCH, dispatched=False)
        if self._closed or self._faulted:
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)

    def _ensure_processor(self) -> None:
        if self._closed or self._faulted:
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
        if self._processor is not None:
            return
        root = verify_qwen_snapshot(self._model_dir)
        try:
            from importlib.metadata import version

            if any(version(name) != expected for name, expected in NATIVE_VERSIONS.items()):
                raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
            import torch
            from transformers import AutoProcessor

            self._torch = torch
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.cuda != "12.8":
                raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
            size = {"shortest_edge": self._limits.min_visual_pixels, "longest_edge": self._limits.max_visual_pixels}
            processor = AutoProcessor.from_pretrained(
                str(root), local_files_only=True, trust_remote_code=False, size=size,
            )
            if (
                type(processor).__name__ != "Qwen3VLProcessor"
                or type(processor.tokenizer).__name__ != "Qwen2TokenizerFast"
                or dict(processor.image_processor.size) != size
            ):
                raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
            self._processor, self._root = processor, root
        except BackendFailure:
            raise
        except MemoryError as exc:
            raise BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False) from exc
        except Exception as exc:
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False) from exc

    def _reject_controls(self, text: str) -> None:
        # Reserved chat/vision tokens cannot be treated as data inside a role.
        # Reject them instead of rewriting the caller's question or KB context.
        if any(token and token in text for token in self._processor.tokenizer.all_special_tokens):
            raise c.ContractError("reserved model control token in runtime text", c.ErrorCode.INVALID_INPUT)

    def _slot_ids(self, context: str) -> list[int]:
        self._reject_controls(context)
        return self._processor.tokenizer.encode(
            _START + "user\n" + KB_HEADER + context + _END + "\n", add_special_tokens=False,
        )

    def count_context_tokens(self, context: str) -> int:
        """Count the exact dedicated KB message, including delimiters/source refs.

        An empty context has zero retrieval tokens; its fixed chat overhead is
        still included in the full native input token count.
        """
        if type(context) is not str:
            raise c.ContractError("KB context must be text")
        with self._lock:
            self._ensure_processor()
            return len(self._slot_ids(context)) if context else 0

    def prepare(
        self, request: c.AssistantRequest, prompt: PromptPlan, *,
        profile: c.ApprovedProfile, limits: AssistantLimits,
    ) -> PreparedCall:
        with self._lock:
            self._check_profile(profile, limits)
            if prompt != build_prompt(request):
                raise BackendFailure(c.ErrorCode.INVALID_INPUT, dispatched=False)
            if (
                request.image.width * request.image.height > limits.max_image_pixels
                or (request.question is not None and len(request.question) > limits.max_question_chars)
            ):
                raise BackendFailure(c.ErrorCode.BUDGET_EXCEEDED, dispatched=False)
            self._ensure_processor()
            processor = self._processor
            try:
                from PIL import Image

                self._reject_controls(prompt.common)
                self._reject_controls(prompt.final)
                slot_ids = self._slot_ids(prompt.kb_context)
                image = Image.frombytes("RGB", (request.image.width, request.image.height), request.image.pixels)
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": prompt.system}]},
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt.common},
                    ]},
                    {"role": "user", "content": [{"type": "text", "text": prompt.kb_message}]},
                    {"role": "user", "content": [{"type": "text", "text": prompt.final}]},
                ]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt", truncation=False, padding=False,
                )
                ids = inputs.input_ids[0].tolist()
                if tuple(inputs.input_ids.shape) != (1, len(ids)) or not bool(inputs.attention_mask.all().item()):
                    raise BackendFailure(c.ErrorCode.TOKEN_TRUNCATION, dispatched=False)

                # With the pinned Qwen template there are four messages plus
                # the assistant start marker. Verify the dedicated KB message
                # exactly and retain the actual token stream outside that slot.
                start_id = processor.tokenizer.convert_tokens_to_ids(_START)
                end_id = processor.tokenizer.convert_tokens_to_ids(_END)
                starts = [i for i, token in enumerate(ids) if token == start_id]
                ends = [i for i, token in enumerate(ids) if token == end_id]
                if (
                    len(starts) != 5 or len(ends) != 4
                    or any(not (starts[i] < ends[i] < starts[i + 1]) for i in range(4))
                    or ids[starts[2]:starts[3]] != slot_ids
                ):
                    raise BackendFailure(c.ErrorCode.TOKEN_TRUNCATION, dispatched=False)
                common_ids = ids[:starts[2]] + ids[starts[3]:]
                grid = inputs.image_grid_thw.tolist()
                if len(grid) != 1 or len(grid[0]) != 3:
                    raise BackendFailure(c.ErrorCode.INVALID_INPUT, dispatched=False)
                visual_pixels = grid[0][1] * grid[0][2] * processor.image_processor.patch_size ** 2
                if not limits.min_visual_pixels <= visual_pixels <= limits.max_visual_pixels:
                    raise BackendFailure(c.ErrorCode.BUDGET_EXCEEDED, dispatched=False)
                pixels = inputs.pixel_values.detach().cpu().contiguous()
                # Hash actual processed inputs; never retain raw images in the
                # trace. The hash is independent of eval/run/KB identifiers.
                common_digest = hashlib.sha256(_json_bytes({
                    "profile_sha256": profile.config_sha256,
                    "image_digest": request.image_digest,
                    "common_token_ids": common_ids,
                    "grid": grid,
                    "pixel_shape": list(pixels.shape),
                    "pixel_dtype": str(pixels.dtype),
                    "pixel_sha256": hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
                })).hexdigest()
                evidence = InputEvidence(
                    input_tokens=len(ids),
                    kb_tokens=len(slot_ids) if prompt.kb_context else 0,
                    shared_inputs_sha256=common_digest,
                )
                return PreparedCall(_NativePrepared(self._owner, inputs, evidence, request.operation, request.allowed_source_ids), evidence)
            except BackendFailure:
                raise
            except c.ContractError as exc:
                raise BackendFailure(exc.code, dispatched=False) from exc
            except MemoryError as exc:
                raise BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False) from exc
            except Exception as exc:
                raise BackendFailure(c.ErrorCode.INTERNAL_ERROR, dispatched=False) from exc

    def _ensure_model(self) -> None:
        self._ensure_processor()
        if self._model is not None:
            return
        torch = self._torch
        try:
            free, _ = torch.cuda.mem_get_info(0)
            if free < _MIN_FREE_MIB * 1024 * 1024:
                raise BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False)
            # Verify before the separate weight load too. The processor may
            # have been initialized earlier for a retrieval token count.
            root = verify_qwen_snapshot(self._root)
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                str(root), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map={"": 0},
            )
            model.eval()
            if (
                type(model).__name__ != "Qwen3VLForConditionalGeneration"
                or not type(model).__module__.startswith("transformers.models.qwen3_vl.")
                or any(parameter.device.type != "cuda" for parameter in model.parameters())
                or any(parameter.is_floating_point() and parameter.dtype != torch.bfloat16 for parameter in model.parameters())
            ):
                raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False)
            torch.cuda.synchronize(0)
            self._model = model
        except BackendFailure:
            raise
        except (MemoryError, torch.OutOfMemoryError) as exc:
            self._faulted = True
            raise BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False) from exc
        except Exception as exc:
            raise BackendFailure(c.ErrorCode.MODEL_UNAVAILABLE, dispatched=False) from exc

    def _structured_prefix(self, payload: _NativePrepared):
        """Build a request-specific grammar from operation and validated sources.

        Reuse only the tokenizer prefix tree; each model call receives a fresh
        parser/state. Never reuse or synthesize semantic output across A/B.
        """
        for key, value in PARSER_ENV.items():
            os.environ[key] = value
        from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
        )
        if self._grammar_tokenizer_data is None:
            self._grammar_tokenizer_data = build_token_enforcer_tokenizer_data(self._processor.tokenizer)
        # LMFE computes an alphabet-without-quotes when constructing the
        # parser. Passing its ASCII default and changing config afterwards
        # loses a Vietnamese first character under minLength; initialize it
        # with the actual pinned tokenizer alphabet before binding.
        config = CharacterLevelParserConfig(alphabet=self._grammar_tokenizer_data.tokenizer_alphabet,
            max_consecutive_whitespaces=1, force_json_field_order=True, max_json_array_length=20)
        parser = JsonSchemaParser(output_schema(payload.operation, payload.allowed_source_ids), config=config)
        return build_transformers_prefix_allowed_tokens_fn(self._grammar_tokenizer_data, parser)

    def generate(
        self, prepared: PreparedCall, *, profile: c.ApprovedProfile, limits: AssistantLimits,
    ) -> GenerationReply:
        with self._lock:
            self._check_profile(profile, limits)
            if (
                type(prepared) is not PreparedCall or type(prepared.payload) is not _NativePrepared
                or prepared.payload.owner is not self._owner or prepared.payload.evidence != prepared.evidence
                or prepared.evidence.input_tokens > limits.max_input_tokens
                or prepared.evidence.kb_tokens > limits.max_context_tokens
            ):
                raise BackendFailure(c.ErrorCode.INVALID_INPUT, dispatched=False)
            started = perf_counter()
            dispatched = False
            generation_started: float | None = None
            raw: str | None = None
            gpu_inputs = {}
            output = None
            try:
                self._ensure_model()
                torch, processor, model = self._torch, self._processor, self._model
                prefix_allowed = self._structured_prefix(prepared.payload)
                # Do not mutate the CPU-side prepared input into a GPU-owned
                # object that might keep tensors alive across requests.
                gpu_inputs = {
                    key: value.to("cuda:0") if torch.is_tensor(value) else value
                    for key, value in prepared.payload.inputs.items()
                }
                generation = copy.deepcopy(model.generation_config)
                generation.do_sample = False
                generation.temperature = None
                generation.top_p = None
                generation.top_k = None
                generation.max_new_tokens = limits.max_new_tokens
                remaining_s = limits.timeout_ms / 1000 - (perf_counter() - started)
                if remaining_s <= 0:
                    raise BackendFailure(c.ErrorCode.TIMEOUT, dispatched=False)
                torch.cuda.synchronize(0)
                generation_started = perf_counter()
                # Native max_time is cooperative; additionally reject a late
                # completion. A controller must not release a busy worker
                # until this synchronous call actually returns.
                with torch.inference_mode():
                    dispatched = True
                    output = model.generate(
                        **gpu_inputs, generation_config=generation,
                        use_model_defaults=False, do_sample=False, max_time=remaining_s,
                        prefix_allowed_tokens_fn=prefix_allowed,
                    )
                torch.cuda.synchronize(0)
                generation_ms = (perf_counter() - generation_started) * 1000
                new_ids = output[:, prepared.evidence.input_tokens:].detach().cpu()
                raw = processor.batch_decode(
                    new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )[0]
                if (perf_counter() - started) * 1000 >= limits.timeout_ms:
                    raise BackendFailure(
                        c.ErrorCode.TIMEOUT, dispatched=True, raw_output=raw, generation_ms=generation_ms,
                    )
                return GenerationReply(raw, generation_ms, int(new_ids.shape[-1]))
            except BackendFailure:
                raise
            except Exception as exc:
                torch = self._torch
                latency = None if generation_started is None else (perf_counter() - generation_started) * 1000
                if isinstance(exc, MemoryError) or (torch is not None and isinstance(exc, torch.OutOfMemoryError)):
                    self._faulted = True
                    raise BackendFailure(
                        c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=dispatched, raw_output=raw, generation_ms=latency,
                    ) from exc
                code = c.ErrorCode.TIMEOUT if isinstance(exc, TimeoutError) else c.ErrorCode.INTERNAL_ERROR
                raise BackendFailure(code, dispatched=dispatched, raw_output=raw, generation_ms=latency) from exc
            finally:
                gpu_inputs.clear()
                output = None
                if self._faulted:
                    self._model = None
                    gc.collect()
                    if self._torch is not None:
                        try:
                            self._torch.cuda.empty_cache()
                        except Exception:
                            pass

    def preload(self, *, profile: c.ApprovedProfile) -> None:
        """Load verified weights without dispatching a generation request."""
        with self._lock:
            self._check_profile(profile, self._limits)
            self._ensure_model()

    def close(self) -> None:
        """Explicit worker shutdown, serialized with active generation."""
        with self._lock:
            self._closed = True
            self._model = None
            self._processor = None
            self._grammar_tokenizer_data = None
            gc.collect()
            if self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
