"""Local development-only PilotImage companion loader and evaluator helpers.

This deliberately does not add a formal data/lock route. Contract 06's shared
validate_manifest handles pilot image rows but only defines question slots for
VlmEvalImage. Here, after the caller's explicit restricted scope confirmation,
we validate the image grants via that shared loader and separately validate the
pilot companion slots before projecting runtime inputs. The immutable candidate
files remain pending; the run records its distinct local-only execution overlay.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping
import warnings

from . import contracts as c, evidence as e
from .assistant_knowledge import LookupIntent, LookupKind


INPUT_NAMES = ("pilot_images.ndjson", "questions.ndjson", "question_plan.json")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
_PLAN_KEYS = {"image_id", "question_id", "sample_id", "lookup_kind", "named_mentions", "explicit_class_ids", "policy_mode"}


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def require(condition: bool, message: str, code=c.ErrorCode.INVALID_SNAPSHOT) -> None:
    if not condition:
        raise c.ContractError(message, code)


def _strict_rows(raw: bytes, cls):
    require(bool(raw) and all(raw.splitlines()), "empty pilot records")
    rows = tuple(e.decode_evidence_record(line) for line in raw.splitlines())
    require(bool(rows) and all(type(item) is cls for item in rows), "unexpected pilot record type")
    return rows


def _unique(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        require(value not in result, "duplicate pilot ID or slot")
        result[value] = row
    return result


def _relative_file(root: Path, ref: str, *, image=False) -> Path:
    # References are POSIX relative paths. Only top-level named manifest files
    # and selected images/ entries are permitted. No access to scorer folders.
    rel = PurePosixPath(ref)
    require(not rel.is_absolute() and ".." not in rel.parts and "\\" not in ref and ":" not in ref,
            "pilot file reference escapes the development store", c.ErrorCode.POLICY_BLOCKED)
    require((len(rel.parts) == 2 and rel.parts[0] == "images") if image else ref in INPUT_NAMES,
            "pilot file reference is not in runtime allowlist", c.ErrorCode.POLICY_BLOCKED)
    path = (root / Path(*rel.parts)).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), "pilot path outside local store", c.ErrorCode.POLICY_BLOCKED)
    if image:
        require(path.parent == root / "images", "pilot image outside images folder", c.ErrorCode.POLICY_BLOCKED)
    return path


@dataclass(frozen=True, slots=True)
class PilotQuestionIntent:
    intent: LookupIntent
    policy: c.PolicyMode


@dataclass(frozen=True, slots=True)
class PilotCorpus:
    root: Path
    manifest: e.ApprovedManifest
    intents: Mapping[tuple[str, str], PilotQuestionIntent]
    original_manifest_sha256: str
    local_execution_manifest_bytes: bytes
    input_bytes: Mapping[str, bytes]

    def load_rgb(self, image_id: str, *, max_pixels: int) -> c.ValidatedRgb:
        row = self.manifest.images.get(image_id)
        require(type(row) is e.PilotImage and row.audit_status is e.AuditStatus.APPROVED,
                "local pilot image not granted", c.ErrorCode.POLICY_BLOCKED)
        path = _relative_file(self.root, row.image_ref, image=True)
        require(0 < path.stat().st_size <= MAX_IMAGE_BYTES, "pilot image exceeds byte budget", c.ErrorCode.BUDGET_EXCEEDED)
        return decode_verified_rgb(path.read_bytes(), expected_sha256=row.image_digest, max_pixels=max_pixels)


def decode_verified_rgb(raw: bytes, *, expected_sha256: str, max_pixels: int) -> c.ValidatedRgb:
    """Decode a pinned static image with the same EXIF and RGB handling for E14."""
    c.verify_sha256(raw, expected_sha256)
    from PIL import Image, ImageOps

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as probe:
                require(probe.format in {"JPEG", "PNG", "WEBP"} and getattr(probe, "n_frames", 1) == 1,
                        "unsupported static image", c.ErrorCode.INVALID_INPUT)
                require(probe.width * probe.height <= max_pixels, "image exceeds pixel budget", c.ErrorCode.BUDGET_EXCEEDED)
                probe.verify()
            with Image.open(BytesIO(raw)) as decoded:
                rgb = ImageOps.exif_transpose(decoded).convert("RGB")
                return c.ValidatedRgb(pixels=rgb.tobytes(), width=rgb.width, height=rgb.height,
                                      image_digest=expected_sha256)
    except c.ContractError:
        raise
    except Exception as exc:
        raise c.ContractError("cannot decode verified image", c.ErrorCode.INVALID_INPUT) from exc


def load_local_pilot_corpus(
    root: Path, *, pins: Mapping[str, str], revision: str, image_count: int, questions_per_image: int,
    scope_ref: str, confirmed_local_dev_scope: bool,
) -> PilotCorpus:
    """Load exact user-confirmed development corpus, no scorer or formal records.

    The caller must already have obtained scope/data-audit confirmation. The
    boolean is not evidence of independent sign-off or a general grant; the CLI
    additionally binds it to a fixed, locally reviewed dataset revision.
    """
    require(confirmed_local_dev_scope is True and bool(scope_ref.strip()), "explicit local pilot scope required",
            c.ErrorCode.POLICY_BLOCKED)
    require(type(image_count) is int and image_count > 0 and type(questions_per_image) is int and questions_per_image > 0,
            "invalid pilot counts")
    require(set(pins) == set(INPUT_NAMES), "pilot input pins must match the runtime allowlist")
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), "pilot store must be a directory")
    raw_inputs = {}
    for name in INPUT_NAMES:
        raw = _relative_file(root, name).read_bytes()
        c.verify_sha256(raw, pins[name])
        raw_inputs[name] = raw
    candidate = _strict_rows(raw_inputs[INPUT_NAMES[0]], e.PilotImage)
    require(len(candidate) == image_count and all(row.audit_status is e.AuditStatus.PENDING for row in candidate),
            "expected exact pending pilot candidate revision; rejected/formal rows not accepted")
    images = _unique(candidate, lambda row: row.image_id)
    for field in ("sample_id", "image_ref", "image_digest", "perceptual_hash"):
        _unique(candidate, lambda row: getattr(row, field))
    for row in candidate:
        require(type(row.perceptual_hash) is str and len(row.perceptual_hash) == 64 and set(row.perceptual_hash) <= {"0", "1"},
                "pilot image missing verified pHash")
        _relative_file(root, row.image_ref, image=True)
        require(bool(row.usage_permission.strip()) and bool(row.source_ref.strip()), "missing pilot source/usage")
    # Check every pair within the exact candidate before a local grant is used.
    for i, row in enumerate(candidate):
        for other in candidate[:i]:
            require(sum(a != b for a, b in zip(row.perceptual_hash, other.perceptual_hash, strict=True)) > 6,
                    "pilot pHash near-duplicate flag")
    questions = _strict_rows(raw_inputs[INPUT_NAMES[1]], e.Question)
    slots = _unique(questions, lambda row: (row.image_id, row.question_id))
    _unique(questions, lambda row: row.sample_id)
    require(Counter(row.image_id for row in questions) == Counter({image_id: questions_per_image for image_id in images}),
            "pilot companion question counts differ from exact cohort")
    plan = c.decode_json(raw_inputs[INPUT_NAMES[2]])
    require(type(plan) is dict and set(plan) == {"revision", "cnn_context", "items"}
            and plan["revision"] == revision and plan["cnn_context"] is None and type(plan["items"]) is list,
            "invalid pilot caller plan")
    intents = {}
    for item in plan["items"]:
        require(type(item) is dict and set(item) == _PLAN_KEYS and item["explicit_class_ids"] == []
                and type(item["named_mentions"]) is list and all(type(x) is str for x in item["named_mentions"]),
                "caller plan contains hidden or invalid runtime metadata", c.ErrorCode.POLICY_BLOCKED)
        slot = (item["image_id"], item["question_id"])
        require(slot in slots and slot not in intents and slots[slot].sample_id == item["sample_id"],
                "caller intent does not align with question")
        try:
            intent = LookupIntent(LookupKind(item["lookup_kind"]), tuple(item["named_mentions"]))
            policy = c.PolicyMode(item["policy_mode"])
        except (ValueError, TypeError) as exc:
            raise c.ContractError("unknown pilot runtime policy/lookup intent", c.ErrorCode.INVALID_INPUT) from exc
        # Offline named lookup is exclusively from the explicitly authored
        # question text. IMAGE_ONLY or caller-supplied breed IDs are not used.
        require((intent.kind is LookupKind.NOT_NEEDED and policy is c.PolicyMode.OBSERVATION_ONLY)
                or (intent.kind is LookupKind.NAMED_BREEDS and policy is c.PolicyMode.BREED_CONTEXT_ALLOWED),
                "unapproved pilot lookup policy", c.ErrorCode.POLICY_BLOCKED)
        intents[slot] = PilotQuestionIntent(intent, policy)
    require(set(intents) == set(slots), "pilot caller intents must cover every question")
    scope = e.EvaluationScope(scope_ref=scope_ref, phase=e.RunPhase.PILOT,
                              image_grants={r.image_ref: e.UsageGrant(source=r.source_ref,
                                                                   usage_permission=r.usage_permission) for r in candidate})
    # Separate locally authorized overlay; never overwrite the pending candidate
    # or issue a formal permission. Validate image grants with the shared loader.
    overlay = b"\n".join(c.encode_record(replace(r, audit_status=e.AuditStatus.APPROVED)) for r in candidate) + b"\n"
    checked = e.validate_manifest(overlay, expected_sha256=digest(overlay), scope=scope)
    checked = replace(checked, questions=slots, questions_sha256=pins[INPUT_NAMES[1]])
    require(not checked.annotations and checked.annotations_sha256 is None and checked.scope.phase is e.RunPhase.PILOT,
            "pilot loader must not contain scorer-only data", c.ErrorCode.POLICY_BLOCKED)
    return PilotCorpus(root=root, manifest=checked, intents=MappingProxyType(intents),
                       original_manifest_sha256=pins[INPUT_NAMES[0]], local_execution_manifest_bytes=overlay,
                       input_bytes=MappingProxyType(raw_inputs))


def execution_questions_bytes(corpus: PilotCorpus) -> bytes:
    raw = b"\n".join(c.encode_record(row) for row in corpus.manifest.questions.values()) + b"\n"
    c.verify_sha256(raw, corpus.manifest.questions_sha256)
    return raw


def restrict_local_pilot_corpus(corpus: PilotCorpus, image_ids: tuple[str, ...], *, scope_ref: str) -> PilotCorpus:
    """Derive an exact, independently scoped comparison cohort from granted IDs."""
    require(corpus.manifest.scope.phase is e.RunPhase.PILOT and bool(image_ids)
            and len(set(image_ids)) == len(image_ids) and set(image_ids) <= set(corpus.manifest.images),
            "invalid local comparison subset", c.ErrorCode.POLICY_BLOCKED)
    wanted = set(image_ids)
    images = {key: row for key, row in corpus.manifest.images.items() if key in wanted}
    questions = {slot: row for slot, row in corpus.manifest.questions.items() if slot[0] in wanted}
    intents = {slot: intent for slot, intent in corpus.intents.items() if slot in questions}
    require(set(questions) == set(intents) and set(slot[0] for slot in questions) == wanted,
            "comparison companion slots are incomplete")
    old_scope = corpus.manifest.scope
    scope = e.EvaluationScope(scope_ref=scope_ref, phase=e.RunPhase.PILOT,
        image_grants={row.image_ref: old_scope.image_grants[row.image_ref] for row in images.values()})
    overlay = b"\n".join(c.encode_record(row) for row in images.values()) + b"\n"
    qraw = b"\n".join(c.encode_record(row) for row in questions.values()) + b"\n"
    checked = e.validate_manifest(overlay, expected_sha256=digest(overlay), scope=scope)
    checked = replace(checked, questions=questions, questions_sha256=digest(qraw))
    return PilotCorpus(root=corpus.root, manifest=checked, intents=MappingProxyType(intents),
        original_manifest_sha256=corpus.original_manifest_sha256, local_execution_manifest_bytes=overlay, input_bytes=corpus.input_bytes)
