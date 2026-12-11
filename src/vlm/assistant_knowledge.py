"""Task 08.03 caller-side binding for the published Knowledge Base V1.

The release loader verifies the independent leader-published pin before using
review records. The caller supplies question intent/complete named spans and
policy; this module does not use scorer labels, model guessing, or a vector DB.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Protocol
import unicodedata

from . import contracts as c
from .assistant import AssistantLimits, AssistantScope
from .knowledge_base import KB_MORPHOLOGY_V1, KB_MORPHOLOGY_VERSION, load_knowledge_base
from .retrieval import render_context, retrieve_knowledge


# Independent trusted handover pin in the leader-authored, merged PR #35.
# The loader requires the caller to provide this pin; it never derives trust
# from the local manifest. This release is source-approved for development,
# not authorization to run formal E14.
PUBLISHED_KB_V1_MANIFEST_SHA256 = "7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b"
PUBLISHED_KB_V1_SHA256 = "baaa9742278ba30d27de6a73d31ac7b47f58f5b52ed171cb0f783f00d74b46f5"
_APPROVAL_ID = "task08.04-kb-v1-20261128"
_APPROVAL_SHA256 = "c9ca2acbbd6beaf1a9a8fa1013122662d9342ad158ff475d4d148fc56525683f"
_MAPPING_SHA256 = "d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c"
_SOURCE_SHA256 = "5d9c5b6cacc453762785cda2a6656994698b9015a48383c55537456226c3e003"
_DESIGN_SHA256 = "1f357e59e3bef38f2e60217ff54e32504c40d068820e369e25e8e84b3b98bbaf"
_REVISION_REVIEW_SHA256 = "2891ca3ef5861004a701fa1204d4529658a62ef3c05593440e9ab9369d8ddedf"
_REVIEWED_CANDIDATE = MappingProxyType({
    "kb": "543243596553cd2ef903891f41417d5e51ab7904330917e22c1d3aa05c05e344",
    "morphology_bank": "ace2fb4b428648f98fd7628a3a773e9fae68dca13d6dfdebccda2f8d3b0fc6ca",
    "mapping": _MAPPING_SHA256,
    "name_bank": "c1bdfde5f1e809a3dcb55f0c0eaeceb8c612c7f57c6761c9def12a2e57174c30",
    "tokenization_audit": "9d893f5750e98b56fe7fef3a1cf23f1544d465103f71fff5e9b5549f4143f15e",
    "source_evidence": _SOURCE_SHA256,
})
_DESIGN_ONLY = frozenset({"fci-211", "imagenet-synsets", "stanford-dogs-paper", "stanford-wordnet"})
_BASE = "outputs/research/vlm/task08_04/"
_MANIFEST_PATH = _BASE + "kb_publication_manifest.json"
_APPROVAL_PATH = _BASE + "kb_source_approval.json"
_SOURCE_PATH = _BASE + "kb_source_review.json"
_KB_PATH = "data/knowledge/vlm/breed_kb.json"
_MAPPING_PATH = "data/metadata/class_mapping.json"
_DESIGN_PATH = "docs/research/vlm/evidence/task08_04/Task08_04_GroupAware_KB_Design.md"


def _require(condition: bool, message: str, code: c.ErrorCode = c.ErrorCode.INVALID_SNAPSHOT) -> None:
    if not condition:
        raise c.ContractError(message, code)


def _read_pinned(root: Path, relative: str, expected: str) -> bytes:
    try:
        # Paths are fixed by the caller's supported release, not taken from an
        # unverified manifest or an uploaded path.
        path = root / relative
        resolved = path.resolve(strict=True)
        _require(resolved.is_relative_to(root) and resolved.is_file() and not path.is_symlink(),
                 "knowledge artifact is not a regular repository file")
        raw = resolved.read_bytes()
    except c.ContractError:
        raise
    except OSError as exc:
        raise c.ContractError("required knowledge artifact unavailable", c.ErrorCode.INVALID_SNAPSHOT) from exc
    c.verify_sha256(raw, expected)
    return raw


def _object(raw: bytes) -> dict:
    value = c.decode_json(raw)
    _require(type(value) is dict, "knowledge release record must be a JSON object")
    return value


@dataclass(frozen=True, slots=True, init=False)
class AssistantKnowledge:
    mapping: c.CanonicalMapping
    knowledge: c.KnowledgeSnapshot
    manifest_sha256: str
    approval_id: str
    vocabulary_version: str
    reviewed_sources: Mapping[str, str]

    def __init__(self) -> None:
        raise TypeError("use load_assistant_knowledge() with the independently supplied manifest pin")

    def __post_init__(self) -> None:
        _require(type(self.mapping) is c.CanonicalMapping and type(self.knowledge) is c.KnowledgeSnapshot,
                 "validated knowledge and mapping required")
        _require(
            self.manifest_sha256 == PUBLISHED_KB_V1_MANIFEST_SHA256
            and self.approval_id == _APPROVAL_ID and self.vocabulary_version == KB_MORPHOLOGY_VERSION
            and self.knowledge.kb_sha256 == PUBLISHED_KB_V1_SHA256
            and self.mapping.mapping_sha256 == _MAPPING_SHA256,
            "unsupported assistant knowledge release",
        )
        object.__setattr__(self, "reviewed_sources", MappingProxyType(dict(self.reviewed_sources)))


def _verify_approval(manifest: dict, approval: dict) -> None:
    _require(manifest["schema_version"] == approval["schema_version"] == 1, "unsupported KB release schema")
    _require(manifest["approval_id"] == approval["approval_id"] == _APPROVAL_ID, "KB approval ID mismatch")
    _require(
        approval["decision_status"] == "APPROVED"
        and approval["decided_by"] == "Đỗ Đông Giang"
        and approval["authority"] == "Trưởng nhóm DogBreedID"
        and approval["decision_date"] == "2026-11-28",
        "KB source review authority mismatch",
    )
    decision = approval["leader_decision"]
    _require(
        decision["formal_evaluation_authorized"] is False
        and decision["direct_claims"] == 20 and decision["claims_with_scope"] == 75
        and decision["runtime_sources"] == 32 and decision["design_only_sources"] == 4,
        "KB approval scope mismatch",
    )
    _require(manifest["reviewed_candidate_hashes"] == approval["reviewed_candidate_hashes"] == dict(_REVIEWED_CANDIDATE),
             "reviewed candidate pins disagree", c.ErrorCode.HASH_MISMATCH)
    _require(manifest["design_sha256"] == approval["design_sha256"] == _DESIGN_SHA256
             and manifest["revision_report_sha256"] == approval["revision_report_sha256"] == _REVISION_REVIEW_SHA256,
             "design/revision review pins disagree", c.ErrorCode.HASH_MISMATCH)
    _require(
        manifest["kb_vocabulary_version"] == approval["kb_vocabulary_version"] == KB_MORPHOLOGY_VERSION,
        "KB vocabulary mismatch",
    )
    _require(approval["source_evidence"] == {"revision": "draft_4", "sha256": _SOURCE_SHA256},
             "source evidence revision mismatch")
    _require(manifest["approval_record"] == {"path": _APPROVAL_PATH, "sha256": _APPROVAL_SHA256}
             and manifest["canonical_mapping"] == {"path": _MAPPING_PATH, "sha256": _MAPPING_SHA256}
             and manifest["source_evidence"] == {"revision": "draft_4", "path": _SOURCE_PATH, "sha256": _SOURCE_SHA256}
             and manifest["kb"] == {"version": "breed-kb-v1", "path": _KB_PATH, "sha256": PUBLISHED_KB_V1_SHA256},
             "published KB artifact references disagree", c.ErrorCode.HASH_MISMATCH)
    # UNPUBLISHED is the historical state in the byte-exact pinned manifest.
    # The merged PR publishes those bytes; do not treat the snapshot as
    # formal-execution authority or edit it to change that historical field.
    _require(manifest["publication_status"] == "UNPUBLISHED"
             and manifest["data_acceptance"] == "PENDING"
             and manifest["formal_evaluation_readiness"] == "BLOCKED",
             "unexpected KB publication/scope record")


def _reviewed_refs(manifest: dict, approval: dict) -> dict[str, str]:
    refs: dict[str, str] = {}
    for source in approval["runtime_sources"]:
        sid = source["source_id"]
        _require(type(sid) is str and sid not in refs and sid not in _DESIGN_ONLY
                 and source["decision"] == "APPROVED_FOR_LISTED_SCOPE"
                 and source["review_ref"] == f"task08.04/source/{_APPROVAL_ID}/{sid}",
                 "invalid runtime source review ref", c.ErrorCode.UNREVIEWED_SOURCE)
        document = source["document"]
        _require(bool(document["version"]) and bool(source["claim_scope"]), "source lacks reviewed scope")
        c.validate_sha256(document["reviewed_raw_sha256"])
        refs[sid] = source["review_ref"]
    design_only = approval["design_only_sources"]
    _require(
        len(refs) == 32 and len(manifest["runtime_approved_source_ids"]) == 32
        and set(manifest["runtime_approved_source_ids"]) == set(refs)
        and len(design_only) == 4 and {source["source_id"] for source in design_only} == _DESIGN_ONLY
        and set(manifest["design_only_source_ids"]) == _DESIGN_ONLY
        and all("review_ref" not in source and source["decision"] == "OUTSIDE_RUNTIME_APPROVAL"
                for source in design_only),
        "runtime/design source boundary mismatch", c.ErrorCode.UNREVIEWED_SOURCE,
    )
    return refs


def _verify_claim_scope(knowledge: c.KnowledgeSnapshot, approval: dict, source_evidence: dict) -> None:
    claims = {(claim["class_id"], claim["attribute_id"]): claim for claim in approval["claims"]}
    _require(len(claims) == len(approval["claims"]) == 95, "approved claim inventory mismatch")
    _require(Counter(claim["decision"] for claim in claims.values()) == {"APPROVED": 20, "APPROVED_WITH_SCOPE": 75},
             "approved claim decisions mismatch")
    original_claims = {
        (breed["class_id"], claim["attribute_id"]): claim
        for breed in source_evidence["draft_3"]["classes"] for claim in breed["claims"]
    }
    _require(set(original_claims) == set(claims), "claim review evidence coverage mismatch")
    per_source = {source["source_id"]: [] for source in approval["runtime_sources"]}
    seen = set()
    for breed in knowledge.data.breeds:
        for attribute in breed.attributes:
            key = (breed.class_id, attribute.attribute_id)
            scope = claims[key]
            payload = {
                "class_id": breed.class_id, "attribute_id": attribute.attribute_id,
                "value": attribute.value, "source_ids": list(attribute.source_ids),
            }
            _require(
                {name: scope[name] for name in payload} == payload
                and scope["canonical_name"] == breed.canonical_name and bool(scope["usage_limitations"]),
                "published KB claim differs from approved scope", c.ErrorCode.UNREVIEWED_SOURCE,
            )
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            c.verify_sha256(encoded, scope["scope_sha256"])
            for field in ("variability_note", "uncertainty_note"):
                note = getattr(attribute, field)
                _require((note is c.MISSING and field not in scope)
                         or (note is not c.MISSING and scope.get(field) == note),
                         "KB claim note differs from approved scope", c.ErrorCode.UNREVIEWED_SOURCE)
            _require(scope["runtime_evidence"] == original_claims[key]["sources"]
                     and tuple(ref["source_id"] for ref in scope["runtime_evidence"]) == attribute.source_ids,
                     "KB claim source evidence differs", c.ErrorCode.UNREVIEWED_SOURCE)
            for sid in attribute.source_ids:
                per_source[sid].append({
                    "class_id": breed.class_id, "attribute_id": attribute.attribute_id,
                    "scope_sha256": scope["scope_sha256"],
                })
            seen.add(key)
    _require(seen == set(claims), "published KB claim inventory differs from approval")
    for source in approval["runtime_sources"]:
        _require(source["claim_scope"] == per_source[source["source_id"]] and bool(source["claim_scope"]),
                 "runtime source claim scope differs", c.ErrorCode.UNREVIEWED_SOURCE)


def load_assistant_knowledge(repository_root: str | Path, *, expected_manifest_sha256: str) -> AssistantKnowledge:
    """Load only the reviewed KB release using an independently provided pin."""
    c.validate_sha256(expected_manifest_sha256)
    _require(expected_manifest_sha256 == PUBLISHED_KB_V1_MANIFEST_SHA256,
             "unrecognized trusted KB manifest pin", c.ErrorCode.HASH_MISMATCH)
    try:
        root = Path(repository_root).resolve(strict=True)
        manifest = _object(_read_pinned(root, _MANIFEST_PATH, expected_manifest_sha256))
        approval = _object(_read_pinned(root, _APPROVAL_PATH, _APPROVAL_SHA256))
        _verify_approval(manifest, approval)
        # Verify the public source/design records; prompt banks are not runtime
        # inputs of the assistant.
        source_evidence = _object(_read_pinned(root, _SOURCE_PATH, _SOURCE_SHA256))
        _read_pinned(root, _DESIGN_PATH, _DESIGN_SHA256)
        refs = _reviewed_refs(manifest, approval)
        mapping = c.decode_canonical_mapping(
            _read_pinned(root, _MAPPING_PATH, _MAPPING_SHA256), expected_sha256=_MAPPING_SHA256,
        )
        knowledge = load_knowledge_base(
            _read_pinned(root, _KB_PATH, PUBLISHED_KB_V1_SHA256), mapping=mapping,
            expected_sha256=PUBLISHED_KB_V1_SHA256, reviewed_sources=refs,
            allowed_attribute_ids=KB_MORPHOLOGY_V1,
        )
        _require(knowledge.data.kb_version == "breed-kb-v1" and len(knowledge.data.breeds) == 30,
                 "published KB version or class count mismatch")
        _require({source.source_id for source in knowledge.data.sources} == set(refs) | _DESIGN_ONLY,
                 "KB source inventory mismatch")
        for source in knowledge.data.sources:
            if source.source_id in _DESIGN_ONLY:
                _require(source.review_status is c.SourceReviewStatus.PENDING and source.review_ref is c.MISSING,
                         "design-only source must not become runtime-approved", c.ErrorCode.UNREVIEWED_SOURCE)
            else:
                _require(source.review_status is c.SourceReviewStatus.APPROVED and source.review_ref == refs[source.source_id],
                         "runtime source review ref mismatch", c.ErrorCode.UNREVIEWED_SOURCE)
        _verify_claim_scope(knowledge, approval, source_evidence)
        release = object.__new__(AssistantKnowledge)
        for field, value in (
            ("mapping", mapping), ("knowledge", knowledge), ("manifest_sha256", expected_manifest_sha256),
            ("approval_id", _APPROVAL_ID), ("vocabulary_version", KB_MORPHOLOGY_VERSION), ("reviewed_sources", refs),
        ):
            object.__setattr__(release, field, value)
        release.__post_init__()
        return release
    except c.ContractError:
        raise
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise c.ContractError("invalid or incomplete pinned KB release", c.ErrorCode.INVALID_SNAPSHOT) from exc


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold()).split())


def _spans(text: str, phrase: str) -> tuple[tuple[int, int], ...]:
    return tuple(match.span() for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


class LookupKind(str, Enum):
    NOT_NEEDED = "not_needed"
    NAMED_BREEDS = "named_breeds"
    IMAGE_ONLY = "image_only"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class LookupIntent:
    """Caller-confirmed target spans from question text or an authorized UI.

    Full named spans are required to distinguish an outside breed containing
    a shorter in-scope alias. This is an explicit F2 trust boundary, not an
    automatic breed-name recognizer.
    """

    kind: LookupKind
    named_mentions: tuple[str, ...] = ()
    explicit_class_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require(type(self.kind) is LookupKind, "invalid lookup intent", c.ErrorCode.INVALID_INPUT)
        _require(type(self.named_mentions) is tuple and all(type(item) is str and item.strip() for item in self.named_mentions),
                 "named breed mentions must be nonblank strings", c.ErrorCode.INVALID_INPUT)
        _require(len({_normalized(item) for item in self.named_mentions}) == len(self.named_mentions),
                 "duplicate named breed mention", c.ErrorCode.INVALID_INPUT)
        _require(type(self.explicit_class_ids) is tuple, "explicit IDs must be a tuple", c.ErrorCode.INVALID_INPUT)
        for cid in self.explicit_class_ids:
            c.validate_class_id(cid)
        _require(len(set(self.explicit_class_ids)) == len(self.explicit_class_ids), "duplicate explicit ID", c.ErrorCode.INVALID_INPUT)
        if self.kind is LookupKind.NAMED_BREEDS:
            _require(bool(self.named_mentions or self.explicit_class_ids), "named lookup needs complete caller targets",
                     c.ErrorCode.INVALID_INPUT)
        else:
            _require(not self.named_mentions and not self.explicit_class_ids,
                     "only named intent may carry explicit breed targets", c.ErrorCode.INVALID_INPUT)


class ContextTokenizer(Protocol):
    @property
    def tokenizer_revision(self) -> str | None: ...

    def count_context_tokens(self, context: str) -> int: ...


@dataclass(frozen=True, slots=True)
class BoundAssistantCall:
    request: c.AssistantRequest
    scope: AssistantScope
    unresolved_mentions: tuple[str, ...]
    image_only: bool

    @property
    def retrieval(self) -> c.ValidatedRetrieval | None:
        return self.scope.retrieval


class AssistantKnowledgeClient:
    """Use the existing deterministic retriever and bind context for Contract 04."""

    def __init__(self, release: AssistantKnowledge, *, trusted_profile: c.ApprovedProfile,
                 tokenizer: ContextTokenizer) -> None:
        _require(type(release) is AssistantKnowledge, "verified KB V1 release required")
        self._release = release
        self._profile = trusted_profile
        self._limits = AssistantLimits.from_profile(trusted_profile)
        _require(trusted_profile.tokenizer_revision is not None
                 and tokenizer.tokenizer_revision == trusted_profile.tokenizer_revision,
                 "retrieval tokenizer does not match profile", c.ErrorCode.INVALID_SNAPSHOT)
        self._tokenizer = tokenizer
        aliases: dict[str, set[int]] = {}
        for breed in release.knowledge.data.breeds:
            for name in (breed.canonical_name, *breed.aliases["vi"], *breed.aliases["en"]):
                aliases.setdefault(_normalized(name), set()).add(breed.class_id)
        self._aliases = MappingProxyType({name: frozenset(ids) for name, ids in aliases.items()})

    def _targets(self, question: str, intent: LookupIntent, *, offline: bool) -> tuple[str, ...]:
        """Check supplied whole spans before delegating matching/order to Thuận."""
        text = _normalized(question)
        confirmed_spans = []
        unresolved = []
        allowed_explicit = set()
        for mention in intent.named_mentions:
            normalized = _normalized(mention)
            matches = _spans(text, normalized)
            _require(bool(matches), "named target is not present in the question", c.ErrorCode.INVALID_INPUT)
            confirmed_spans.extend(matches)
            ids = self._aliases.get(normalized)
            if ids is None:
                # Pass the entire outside name, including any in-scope
                # subphrase, so longest-match retrieval records a miss.
                unresolved.append(mention)
            elif len(ids) == 1:
                allowed_explicit.update(ids)
        for alias in self._aliases:
            for start, end in _spans(text, alias):
                _require(any(left <= start and end <= right for left, right in confirmed_spans),
                         "caller must confirm the complete named breed spans before lookup",
                         c.ErrorCode.INVALID_INPUT)
        if offline:
            _require(set(intent.explicit_class_ids).issubset(allowed_explicit),
                     "offline explicit IDs must be supported by unambiguous names in the question",
                     c.ErrorCode.POLICY_BLOCKED)
        return tuple(unresolved)

    def bind(
        self, *, image: c.ValidatedRgb, operation: c.Operation, question: str | None,
        policy_mode: c.PolicyMode, intent: LookupIntent, use_kb: bool,
        cnn_context: c.AllowedCNNContext | None = None,
        intermediate_attributes: tuple[c.AttributeObservation, ...] | None = None,
        eval_ref=c.MISSING, offline: bool = False,
    ) -> BoundAssistantCall:
        _require(type(eval_ref) is not c.EvalRef or "_formal_" not in eval_ref.run_id,
                 "development caller requires a separately validated formal run/lock before formal binding",
                 c.ErrorCode.POLICY_BLOCKED)
        return self._bind(image=image, operation=operation, question=question, policy_mode=policy_mode,
                          intent=intent, use_kb=use_kb, cnn_context=cnn_context,
                          intermediate_attributes=intermediate_attributes, eval_ref=eval_ref, offline=offline)

    def _bind(
        self, *, image: c.ValidatedRgb, operation: c.Operation, question: str | None,
        policy_mode: c.PolicyMode, intent: LookupIntent, use_kb: bool,
        cnn_context: c.AllowedCNNContext | None = None,
        intermediate_attributes: tuple[c.AttributeObservation, ...] | None = None,
        eval_ref=c.MISSING, offline: bool = False,
    ) -> BoundAssistantCall:
        """Bind runtime fields after the calling evaluator has checked its scope."""
        _require(type(image) is c.ValidatedRgb and type(operation) is c.Operation and type(intent) is LookupIntent,
                 "validated image, operation and caller intent required", c.ErrorCode.INVALID_INPUT)
        _require(type(policy_mode) is c.PolicyMode and type(offline) is bool and type(use_kb) is bool,
                 "explicit caller policy and scope required", c.ErrorCode.INVALID_INPUT)
        _require((eval_ref is not c.MISSING) == offline and (eval_ref is c.MISSING or type(eval_ref) is c.EvalRef),
                 "offline request requires its own eval ref", c.ErrorCode.INVALID_INPUT)
        _require(cnn_context is None or type(cnn_context) is c.AllowedCNNContext,
                 "validated CNN context required", c.ErrorCode.INVALID_INPUT)
        _require(image.width * image.height <= self._limits.max_image_pixels,
                 "image exceeds profile budget", c.ErrorCode.BUDGET_EXCEEDED)
        if operation is c.Operation.ATTRIBUTES:
            _require(question is None and intent.kind is LookupKind.NOT_NEEDED and intermediate_attributes is None,
                     "attribute extraction precedes retrieval and VQA", c.ErrorCode.INVALID_INPUT)
        else:
            _require(type(question) is str and bool(question.strip()), "VQA question required", c.ErrorCode.INVALID_INPUT)
            _require(len(question) <= self._limits.max_question_chars, "question exceeds profile budget", c.ErrorCode.BUDGET_EXCEEDED)
            _require(operation is c.Operation.VQA or intermediate_attributes is None,
                     "only VQA can consume a shared attribute snapshot", c.ErrorCode.INVALID_INPUT)
        if offline:
            if eval_ref.experiment_id == "E14-A":
                _require(not use_kb, "E14-A cannot use KB", c.ErrorCode.POLICY_BLOCKED)
            elif eval_ref.experiment_id == "E14-B" and operation is not c.Operation.ATTRIBUTES:
                _require(use_kb, "E14-B must retain KB provenance even if lookup misses", c.ErrorCode.INVALID_SNAPSHOT)
            else:
                _require(eval_ref.experiment_id == "E14-B", "invalid assistant experiment", c.ErrorCode.INVALID_INPUT)

        if policy_mode is c.PolicyMode.OBSERVATION_ONLY and cnn_context is not None:
            # Never forward the breed ID/name when caller policy prohibits them.
            cnn_context = c.AllowedCNNContext(status=cnn_context.status)
        elif not offline and policy_mode is c.PolicyMode.BREED_CONTEXT_ALLOWED:
            _require(cnn_context is not None and cnn_context.status is c.CNNStatus.ACCEPT,
                     "runtime breed context requires CNN ACCEPT", c.ErrorCode.POLICY_BLOCKED)

        retrieval = None
        unresolved: tuple[str, ...] = ()
        image_only = False
        context = ""
        sources: tuple[str, ...] = ()
        provenance = c.ContextProvenance(
            retrieval_status=c.RetrievalStatus.NOT_APPLICABLE, kb_version=None, kb_sha256=None,
            context_sha256=hashlib.sha256(b"").hexdigest(),
        )
        if use_kb and operation is not c.Operation.ATTRIBUTES:
            applicable = policy_mode is c.PolicyMode.BREED_CONTEXT_ALLOWED and intent.kind is not LookupKind.NOT_NEEDED
            if applicable:
                unresolved = self._targets(question, intent, offline=offline)
                image_only = intent.kind is LookupKind.IMAGE_ONLY
            kb = self._release.knowledge
            lookup = c.RetrievalRequest(
                question=question, explicit_class_ids=intent.explicit_class_ids if applicable else (),
                cnn_context=cnn_context, kb_version=kb.data.kb_version, kb_sha256=kb.kb_sha256,
                context_budget=c.ContextBudget(
                    max_tokens=self._limits.max_context_tokens, tokenizer_revision=self._profile.tokenizer_revision,
                ),
                lookup_applicable=applicable,
            )
            result = retrieve_knowledge(
                lookup, knowledge=kb, count_context_tokens=self._tokenizer.count_context_tokens,
                policy_mode=policy_mode, unresolved_mentions=unresolved, image_only=image_only,
            )
            retrieval = c.validate_retrieval_result(
                result, request=lookup, knowledge=kb, token_counter=self._tokenizer.count_context_tokens,
                render_context=render_context, policy_mode=policy_mode,
            )
            context, sources = result.context, result.source_ids
            # E14-B keeps the approved KB pins even for miss, ambiguous,
            # retrieval_error, or a policy-disabled lookup. No silent A switch.
            provenance = c.ContextProvenance(
                retrieval_status=result.status, kb_version=result.kb_version, kb_sha256=result.kb_sha256,
                context_sha256=hashlib.sha256(context.encode("utf-8")).hexdigest(),
            )
        request = c.AssistantRequest(
            image=image, image_digest=image.image_digest, profile_id=self._profile.profile_id,
            operation=operation, question=question, cnn_context=cnn_context,
            intermediate_attributes=intermediate_attributes, kb_context=context, allowed_source_ids=sources,
            context_provenance=provenance, policy_mode=policy_mode, eval_ref=eval_ref,
        )
        scope = AssistantScope(policy_mode, offline=offline, mapping=self._release.mapping, retrieval=retrieval)
        c.validate_assistant_request(
            request, profile=self._profile, policy_mode=policy_mode,
            mapping=scope.mapping, retrieval=retrieval, offline=offline,
        )
        return BoundAssistantCall(request, scope, unresolved, image_only)
