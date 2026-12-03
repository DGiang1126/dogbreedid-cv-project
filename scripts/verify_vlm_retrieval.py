"""Task 08.03 native KB V1/F2 development checks on synthetic RGB only.

Uses the public reviewed KB release and local pinned Qwen model. Does not load
Train, Validation, VLM-Eval, Official Test, or scorer inputs; not an E14 run.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from src.vlm import contracts as c  # noqa: E402
from src.vlm.assistant import AssistantAdapter, build_prompt  # noqa: E402
from src.vlm.assistant_knowledge import (  # noqa: E402
    AssistantKnowledgeClient, LookupKind, LookupIntent, PUBLISHED_KB_V1_MANIFEST_SHA256,
    PUBLISHED_KB_V1_SHA256, load_assistant_knowledge,
)
from src.vlm.qwen_backend import QwenLocalBackend, qwen_config_sha256  # noqa: E402
from src.vlm.retrieval import render_context  # noqa: E402
from scripts.verify_vlm_assistant import LIMITS, candidate_profile, synthetic_rgb  # noqa: E402
from vlm_foundation import fixtures as f  # noqa: E402


POLICY = c.PolicyMode.BREED_CONTEXT_ALLOWED


def named(*mentions: str) -> LookupIntent:
    return LookupIntent(LookupKind.NAMED_BREEDS, tuple(mentions))


def output(value: dict) -> None:
    print(json.dumps(value, ensure_ascii=False), flush=True)


def bind(client, image, question, intent, **changes):
    kwargs = {
        "image": image, "operation": c.Operation.VQA, "question": question,
        "intent": intent, "policy_mode": POLICY, "use_kb": True,
        "eval_ref": f.make_eval_ref("E14-B"), "offline": True,
    }
    kwargs.update(changes)
    return client.bind(**kwargs)


def assert_retrieval(bound, profile, release):
    request, result = bound.request, bound.retrieval.result
    c.validate_assistant_request(
        request, profile=profile, policy_mode=bound.scope.policy_mode, mapping=release.mapping,
        retrieval=bound.retrieval, offline=bound.scope.offline,
    )
    assert result.kb_sha256 == PUBLISHED_KB_V1_SHA256
    assert request.context_provenance.kb_sha256 == result.kb_sha256
    assert request.context_provenance.retrieval_status is result.status
    assert request.kb_context == result.context == render_context(result.entries)
    assert request.allowed_source_ids == result.source_ids
    assert set(result.source_ids) <= release.reviewed_sources.keys()
    assert result.truncation.used_tokens <= result.truncation.budget_tokens
    assert request.context_provenance.context_sha256 == hashlib.sha256(result.context.encode("utf-8")).hexdigest()
    return result


def check_native_case(case, bound, profile, release, backend, expected_status, expected_ids, *, expected_candidates=()):
    result = assert_retrieval(bound, profile, release)
    assert result.status is expected_status and result.resolved_class_ids == expected_ids
    assert tuple(cid for item in result.per_breed for cid in item.candidate_class_ids) == expected_candidates
    prepared = backend.prepare(bound.request, build_prompt(bound.request), profile=profile, limits=LIMITS)
    assert prepared.evidence.kb_tokens == result.truncation.used_tokens
    assert prepared.evidence.input_tokens <= LIMITS.max_input_tokens
    output({
        "case": case, "status": result.status.value, "resolved_ids": result.resolved_class_ids,
        "per_breed": [c.decode_json(c.encode_record(item)) for item in result.per_breed],
        "source_ids": result.source_ids, "kb_tokens": result.truncation.used_tokens,
        "omitted_attributes": result.truncation.omitted_attribute_count,
        "full_input_tokens": prepared.evidence.input_tokens,
        "unresolved_mentions": bound.unresolved_mentions, "image_only": bound.image_only,
        "context_sha256": bound.request.context_provenance.context_sha256,
    })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--require-success", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    release = load_assistant_knowledge(ROOT, expected_manifest_sha256=PUBLISHED_KB_V1_MANIFEST_SHA256)
    profile = replace(candidate_profile(), profile_id="synthetic-qwen-stage4")
    image = synthetic_rgb()
    output({
        "scope": "synthetic_stage4_development_only", "kb_version": release.knowledge.data.kb_version,
        "kb_sha256": release.knowledge.kb_sha256, "manifest_sha256": release.manifest_sha256,
        "breeds": len(release.knowledge.data.breeds), "attributes": sum(len(row.attributes) for row in release.knowledge.data.breeds),
        "approved_runtime_sources": len(release.reviewed_sources), "profile_sha256": profile.config_sha256,
    })
    backend = QwenLocalBackend(args.model_dir, trusted_profile=profile)
    try:
        client = AssistantKnowledgeClient(release, trusted_profile=profile, tokenizer=backend)
        cases = (
            ("unicode_longest_multi", unicodedata.normalize("NFD", "CHÓ   HUSKY SIBERIA, Border Collie và Collie"),
             named("chó husky siberia", "Border Collie", "Collie"), c.RetrievalStatus.HIT, (2, 23, 21), ()),
            ("poodle_ambiguous", "Poodle có đặc điểm gì?", named("Poodle"), c.RetrievalStatus.AMBIGUOUS, (), (6, 7, 8)),
            ("husky_ambiguous", "Husky là giống nào?", named("Husky"), c.RetrievalStatus.AMBIGUOUS, (), (0, 2)),
            ("outside_long_name", "American Cocker Spaniel có tai thế nào?", named("American Cocker Spaniel"),
             c.RetrievalStatus.MISS, (), ()),
            ("outside_vs_known", "So sánh American Cocker Spaniel và English Cocker Spaniel",
             named("American Cocker Spaniel", "English Cocker Spaniel"), c.RetrievalStatus.PARTIAL_HIT, (17,), ()),
            ("unknown_vs_known", "So sánh Samoyed và Border Collie", named("Samoyed", "Border Collie"),
             c.RetrievalStatus.PARTIAL_HIT, (23,), ()),
            ("not_needed", "Ảnh có màu gì?", LookupIntent(LookupKind.NOT_NEEDED),
             c.RetrievalStatus.NOT_APPLICABLE, (), ()),
        )
        for case, question, intent, status, ids, candidates in cases:
            rr = check_native_case(case, bind(client, image, question, intent), profile, release, backend,
                                   status, ids, expected_candidates=candidates)
            if case.startswith("outside"):
                assert rr.per_breed[0].mention == "american cocker spaniel"
                assert rr.per_breed[0].status is c.BreedLookupStatus.MISS

        cnn = c.AllowedCNNContext(status=c.CNNStatus.ACCEPT, class_id=24, canonical_name="Golden Retriever")
        obs = bind(client, image, "Golden Retriever?", named("Golden Retriever"),
                   policy_mode=c.PolicyMode.OBSERVATION_ONLY, cnn_context=cnn)
        assert obs.request.cnn_context.class_id is c.MISSING
        check_native_case("observation_only", obs, profile, release, backend, c.RetrievalStatus.NOT_APPLICABLE, ())
        runtime = {"offline": False, "eval_ref": c.MISSING, "cnn_context": cnn}
        check_native_case("image_only_cnn", bind(client, image, "Giống trong ảnh có đặc điểm gì?",
                                                 LookupIntent(LookupKind.IMAGE_ONLY), **runtime),
                          profile, release, backend, c.RetrievalStatus.HIT, (24,))
        check_native_case("named_never_cnn_fallback", bind(client, image, "Doberman?", named("Doberman"), **runtime),
                          profile, release, backend, c.RetrievalStatus.MISS, ())
        for label, question, intent, changes in (
            ("unconfirmed_alias", "American Cocker Spaniel", LookupIntent(LookupKind.UNRESOLVED), {}),
            ("invalid_image_only", "Husky", LookupIntent(LookupKind.IMAGE_ONLY), runtime),
            ("runtime_ood", "Poodle", named("Poodle"), {"offline": False, "eval_ref": c.MISSING,
                                                       "cnn_context": c.AllowedCNNContext(status=c.CNNStatus.OOD_REJECT)}),
        ):
            try:
                bind(client, image, question, intent, **changes)
            except c.ContractError as exc:
                output({"case": label, "blocked_before_model": True, "error_code": exc.code.value})
            else:
                raise RuntimeError("untrusted caller input unexpectedly bound")

        # Temporary independent proposal profiles for budget fault/partial tests.
        # Use the same native tokenizer revision, not a word/character estimate.
        collie = release.knowledge.data.breeds[21]
        first_entry = c.RetrievedEntry(class_id=21, canonical_name=collie.canonical_name, attributes=collie.attributes[:1])
        first_budget = backend.count_context_tokens(render_context((first_entry,)))
        for budget, status in ((1, c.RetrievalStatus.MISS), (first_budget, c.RetrievalStatus.PARTIAL_HIT)):
            small_limits = replace(LIMITS, max_context_tokens=budget)
            small_profile = replace(profile, profile_id=f"synthetic-budget-{budget}", limits=small_limits.as_dict(),
                                    config_sha256=qwen_config_sha256(small_limits))
            small = AssistantKnowledgeClient(release, trusted_profile=small_profile, tokenizer=backend)
            bound = bind(small, image, "Collie và Border Collie", named("Collie", "Border Collie"))
            result = assert_retrieval(bound, small_profile, release)
            assert result.status is status and result.resolved_class_ids == (21, 23)
            assert result.truncation.applied
            if status is c.RetrievalStatus.PARTIAL_HIT:
                assert result.entries == (first_entry,)
                assert result.per_breed[1].reason == "budget_exhausted"
            else:
                assert not result.entries
            output({"case": "native_budget", "budget": budget, "status": status.value,
                    "used_tokens": result.truncation.used_tokens, "omitted": result.truncation.omitted_attribute_count,
                    "resolved_ids": result.resolved_class_ids, "source_ids": result.source_ids})

        question = (
            "Theo kiến thức về giống Miniature Poodle, bộ lông điển hình như thế nào? "
            "Không nhận định giống trong ảnh. Nếu dùng dữ liệu KB hãy ghi ID nguồn."
        )
        intent = named("Miniature Poodle")
        a = bind(client, image, question, intent, use_kb=False, eval_ref=f.make_eval_ref("E14-A"))
        b = bind(client, image, question, intent)
        a_prepared = backend.prepare(a.request, build_prompt(a.request), profile=profile, limits=LIMITS)
        b_prepared = backend.prepare(b.request, build_prompt(b.request), profile=profile, limits=LIMITS)
        assert a_prepared.evidence.shared_inputs_sha256 == b_prepared.evidence.shared_inputs_sha256
        assert a_prepared.evidence.kb_tokens == 0 and a.request.context_provenance.kb_sha256 is None
        assert b_prepared.evidence.kb_tokens == b.retrieval.result.truncation.used_tokens
        output({"case": "actual_kb_common_input_parity", "status": "PASS",
                "a": asdict(a_prepared.evidence), "b": asdict(b_prepared.evidence),
                "allowed_b_sources": b.request.allowed_source_ids})
        if args.prepare_only:
            return 0
        import torch

        torch.set_num_threads(4)
        failures = 0
        for name, bound in (("without_kb", a), ("with_kb_v1", b)):
            consumer = AssistantAdapter(backend, trusted_profile=profile, scope=bound.scope)
            torch.cuda.reset_peak_memory_stats()
            execution = consumer.execute_with_capture(bound.request, profile=profile)
            result = execution.result
            ok = result.status is c.BranchOutcome.OK
            failures += not ok
            if ok:
                assert set(result.generated.source_ids) <= set(bound.request.allowed_source_ids)
            output({
                "synthetic_generation": name, "status": result.status.value,
                "model_invoked": execution.model_invoked, "parse_status": execution.parse_status.value,
                "schema_validation_status": execution.schema_validation_status.value,
                "raw_output": execution.raw_output,
                "source_allowlist": bound.request.allowed_source_ids,
                "generated_source_ids": result.generated.source_ids if ok else None,
                "input_evidence": None if execution.input_evidence is None else asdict(execution.input_evidence),
                "output_tokens": execution.output_tokens, "generation_ms": execution.generation_ms,
                "end_to_end_ms": result.latency_ms,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "result": c.decode_json(c.encode_record(result)),
            })
        return int(args.require_success and failures != 0)
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
