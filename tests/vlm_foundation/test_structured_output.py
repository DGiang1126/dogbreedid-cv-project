"""Verify generation-time schema is derived only from the public DTO contract."""
import json

import pytest

from src.vlm import contracts as c
from src.vlm.structured_output import output_schema, schema_sha256, grammar_spec


def example(operation, sources=()):
    attrs = []
    if operation is not c.Operation.VQA:
        for name, values in c.ATTRIBUTE_VOCABULARY_V1.items():
            attrs.append({"attribute_id": name, "visibility": "observed", "value": ["black", "white", "tan"] if name == "coat_color" else values[0]})
    return {"attributes": attrs, "answer_vi": None if operation is c.Operation.ATTRIBUTES else "Example answer",
        "disposition": "not_applicable" if operation is c.Operation.ATTRIBUTES else "answered", "uncertainty": "low",
        "abstention_reason": None, "source_ids": list(sources)}


def test_grammar_shape_is_operation_bound_without_hidden_data():
    spec = grammar_spec()
    assert set(spec["schemas_no_sources"]) == {op.value for op in c.Operation}
    assert output_schema(c.Operation.ATTRIBUTES, ())["properties"]["disposition"]["enum"] == ["not_applicable"]
    assert output_schema(c.Operation.VQA, ())["anyOf"][0]["properties"]["attributes"]["maxItems"] == 0
    combined = output_schema(c.Operation.ATTRIBUTES_AND_VQA, ("s1", "s2"))["anyOf"][0]
    assert combined["properties"]["attributes"]["minItems"] == 8
    assert combined["properties"]["source_ids"]["items"]["enum"] == ["s1", "s2"]
    assert schema_sha256(c.Operation.VQA, ("s1",)) != schema_sha256(c.Operation.VQA, ())
    assert schema_sha256(c.Operation.VQA, ()) == schema_sha256(c.Operation.VQA, ())
    with pytest.raises(c.ContractError):
        output_schema(c.Operation.ATTRIBUTES, ("s1",))


def accepts(schema, generated):
    parser_mod = pytest.importorskip("lmformatenforcer")
    parser = parser_mod.JsonSchemaParser(schema)
    raw = json.dumps(generated, ensure_ascii=True, separators=(",", ":"))
    for char in raw:
        if char not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(char)
    return parser.can_end()


@pytest.mark.parametrize("operation", tuple(c.Operation))
def test_lmfe_accepts_valid_structured_content(operation):
    sources = () if operation is c.Operation.ATTRIBUTES else ("source-1",)
    generated = example(operation, sources)
    assert accepts(output_schema(operation, sources), generated)


def test_lmfe_rejects_observed_color_wrong_value_type_and_invalid_attribute_disposition():
    schema = output_schema(c.Operation.ATTRIBUTES, ())
    wrong_color = example(c.Operation.ATTRIBUTES)
    next(a for a in wrong_color["attributes"] if a["attribute_id"] == "coat_color")["value"] = "black, white"
    assert not accepts(schema, wrong_color)
    wrong_disposition = example(c.Operation.ATTRIBUTES)
    wrong_disposition["disposition"] = "observed"
    assert not accepts(schema, wrong_disposition)


def test_lmfe_rejects_unallowed_source_enum():
    schema = output_schema(c.Operation.VQA, ("source-1",))
    assert not accepts(schema, example(c.Operation.VQA, ("made-up-source",)))


def test_lmfe_disposition_conditions():
    schema = output_schema(c.Operation.VQA, ())
    answered_null = example(c.Operation.VQA)
    answered_null["answer_vi"] = None
    assert not accepts(schema, answered_null)
    abstained = example(c.Operation.VQA)
    abstained["answer_vi"] = None
    abstained["disposition"] = "abstained"
    assert not accepts(schema, abstained)
    abstained["abstention_reason"] = "Insufficient visual evidence"
    assert accepts(schema, abstained)


def test_raw_contract_retains_exact_palette_and_no_overclaim():
    # A grammar library supporting a subset of JSON Schema is not the final
    # validator for unique attr IDs, palette order or semantic quality.
    generated = example(c.Operation.ATTRIBUTES)
    next(a for a in generated["attributes"] if a["attribute_id"] == "coat_color")["value"] = ["white", "black"]
    with pytest.raises(c.ContractError):
        c.decode_record(json.dumps(generated).encode(), c.GeneratedContent)


def test_unicode_parser_initialization_accepts_vietnamese_first_character():
    lmfe = pytest.importorskip("lmformatenforcer")
    content = example(c.Operation.VQA)
    content["answer_vi"] = "Đây là ảnh chó có lông đen."
    raw = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    alphabet = "".join(sorted(set(lmfe.CharacterLevelParserConfig().alphabet) | set(raw)))
    cfg = lmfe.CharacterLevelParserConfig(alphabet=alphabet, max_consecutive_whitespaces=1,
        force_json_field_order=True, max_json_array_length=20)
    parser = lmfe.JsonSchemaParser(output_schema(c.Operation.VQA, ()), config=cfg)
    for char in raw:
        assert char in parser.get_allowed_characters(), char
        parser = parser.add_character(char)
    assert parser.can_end()
