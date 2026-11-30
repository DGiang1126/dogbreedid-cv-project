"""Proposed native generation-time JSON grammar for Contract 04.

The grammar constrains form, not visual facts or reference answers. All
semantic choices still come from the model. The strict decoder/validator
remains the authority: no repair, normalization, fence stripping or retry.
This module imports no optional model/parser packages at import time.
"""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Iterable

from . import contracts as c


GRAMMAR_VERSION = "contract04-json-schema-native-v3-consistent-disposition-proposal"
GRAMMAR_DEPENDENCIES = {
    "lm-format-enforcer": "0.11.3", "pydantic": "1.10.24", "interegular": "0.3.3",
    "packaging": "26.4", "typing-extensions": "4.16.0", "PyYAML": "6.0.4",
}
WHEEL_SHA256 = {
    "lm_format_enforcer-0.11.3-py3-none-any.whl": "cf586350875def1ae7a8fba84fcbbfc8371424b6c9d05c1fcba70aa233fbf06f",
    "pydantic-1.10.24-py3-none-any.whl": "093768eba26db55a88b12f3073017e3fdee319ef60d3aef5c6c04a4e484db193",
    "interegular-0.3.3-py37-none-any.whl": "b0c07007d48c89d6d19f7204972d369b2a77222722e126b6aa63aa721dc3b19c",
}
PARSER_ENV = {"LMFE_MAX_CONSECUTIVE_WHITESPACES": "1", "LMFE_STRICT_JSON_FIELD_ORDER": "1", "LMFE_MAX_JSON_ARRAY_LENGTH": "20"}
FREE_TEXT_LIMIT = 2000  # Match profile max_answer_chars; don't force a short mid-word cutoff.
REASON_TEXT_LIMIT = 2000


def enum_string(values: Iterable[str]) -> dict:
    return {"type": "string", "enum": list(values)}


def obj(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def nullable_text(max_length: int) -> dict:
    return {"anyOf": [{"type": "string", "minLength": 1, "maxLength": max_length}, {"type": "null"}]}


def required_text(max_length: int) -> dict:
    return {"type": "string", "minLength": 1, "maxLength": max_length}


def attribute_items() -> dict:
    alternatives = []
    for key, values in c.ATTRIBUTE_VOCABULARY_V1.items():
        if key == "coat_color":
            # LMFE supports array item types and cardinality, but not every
            # JSON Schema keyword (e.g. uniqueness/order). Contract 04 still
            # verifies the exact palette order and no duplicates after raw generation.
            observed_value = {"type": "array", "items": enum_string(values), "minItems": 1, "maxItems": len(values)}
        else:
            observed_value = enum_string(values)
        alternatives.append(obj({"attribute_id": enum_string((key,)), "visibility": enum_string(("observed",)), "value": observed_value}))
        alternatives.append(obj({"attribute_id": enum_string((key,)),
            "visibility": enum_string(("unknown", "not_visible", "not_applicable")), "value": {"type": "null"}}))
    return {"anyOf": alternatives}


def output_schema(operation: c.Operation, allowed_source_ids: tuple[str, ...]) -> dict:
    if type(operation) is not c.Operation or type(allowed_source_ids) is not tuple or len(set(allowed_source_ids)) != len(allowed_source_ids):
        raise c.ContractError("invalid grammar input")
    if operation is c.Operation.ATTRIBUTES and allowed_source_ids:
        raise c.ContractError("attributes-only grammar must not contain source IDs", c.ErrorCode.POLICY_BLOCKED)
    extraction = operation is c.Operation.ATTRIBUTES
    attrs = {"type": "array", "minItems": 0, "maxItems": 0, "items": {"type": "null"}} if operation is c.Operation.VQA else {
        "type": "array", "minItems": len(c.ATTRIBUTE_VOCABULARY_V1), "maxItems": len(c.ATTRIBUTE_VOCABULARY_V1), "items": attribute_items()}
    sources = {"type": "array", "minItems": 0, "maxItems": len(allowed_source_ids),
        "items": enum_string(allowed_source_ids) if allowed_source_ids else {"type": "null"}}
    def variant(disposition, answer, reason):
        return obj({"attributes": attrs, "answer_vi": answer, "disposition": enum_string((disposition,)),
            "uncertainty": enum_string(tuple(v.value for v in c.Uncertainty)), "abstention_reason": reason,
            "source_ids": sources})
    if extraction:
        return variant("not_applicable", {"type": "null"}, {"type": "null"})
    # The two forms are grammar alternatives, not a post-generation correction.
    # In particular, answered cannot be null and abstained must give a reason.
    return {"anyOf": [variant("answered", required_text(FREE_TEXT_LIMIT), {"type": "null"}),
                      variant("abstained", nullable_text(FREE_TEXT_LIMIT), required_text(REASON_TEXT_LIMIT))]}


def grammar_spec() -> dict:
    """Static profile digest includes the output policy and dependency pins."""
    return {"version": GRAMMAR_VERSION, "dependencies": GRAMMAR_DEPENDENCIES, "wheel_sha256": WHEEL_SHA256,
        "tokenizer_alphabet_initialization": "initialize JsonSchemaParser CharacterLevelParserConfig with native tokenizer alphabet before parser construction (including minLength strings)",
        "parser_environment": PARSER_ENV, "free_text_limit": FREE_TEXT_LIMIT, "reason_text_limit": REASON_TEXT_LIMIT,
        "schemas_no_sources": {op.value: output_schema(op, ()) for op in c.Operation},
        "schema_source_allowlist_example": output_schema(c.Operation.VQA, ("illustrative-source-id",)),
        "rule": "operation and the validated request's allowed_source_ids determine constraints; no labels or annotation. Strict post-generation validation retained."}


def schema_sha256(operation: c.Operation, allowed_source_ids: tuple[str, ...]) -> str:
    return sha256(json.dumps(output_schema(operation, allowed_source_ids), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
