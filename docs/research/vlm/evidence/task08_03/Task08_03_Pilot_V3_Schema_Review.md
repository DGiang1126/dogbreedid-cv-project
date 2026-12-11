# Task 08.03 — V3 feasibility finding on Pilot-40

**Status:** `ABORTED_BY_OPERATOR_FOR_SCHEMA_FEASIBILITY_REVIEW` (not formal E14, not a completed full pilot).

After local development scope and non-overlap confirmation, profile `bed510bd0d8b052572c510261339a28de66b90cb851beabbf960bc6a7b4c9264` was started on the fixed Pilot-40 cohort. At the 8-image checkpoint (6 canonical dog images, 1 outside-scope dog, 1 non-dog), both pairs passed Contract 06 stage/trace binding. Due to a repeated structural feasibility problem, the operator stopped this candidate before the rest of the cohort. All generated raw records, failures, preflight records, source pins, and exact pinned source snapshot are preserved outside Git. No results were replaced or selectively retried.

| Condition (first 8 completed images only) | Valid VQA results / 24 | Notes |
| --- | ---: | --- |
| Single-pass A | 10/24 (41.67%) | 14 schema failures with observed `coat_color` as a JSON string |
| Single-pass B | 8/24 (33.33%) | 16 schema failures with observed `coat_color` as a JSON string |
| Multi-pass A | 3/24 (12.50%) | Seven failed shared extractions blocked 21 answer slots |
| Multi-pass B | 3/24 (12.50%) | Same shared extraction failures, with no fabricated answer calls |

Shared extraction: 1/8 successful. Seven failed extraction outputs were parseable JSON but emitted `coat_color` as a string rather than an ordered non-empty array, and emitted `disposition="observed"` rather than the attributes-only literal `"not_applicable"`. There were 96 question traces/480 planned and 62 persisted actual invocations. The process was interrupted after the 8-image validator checkpoint; its normal finalizer did not execute. The separate operator stop record documents the termination, not a successful full run. The partial percentages refer solely to the completed 8-image prefix, not to the entire 40-image cohort.

## Review action

The parser and Contract 04 validators are functioning as designed. Do not convert a color string into an array or replace an invalid disposition after generation. The next candidate will change only the prompt template (new profile/config digest): give an unambiguous literal JSON array example for `coat_color`, distinguish attribute `visibility` from VQA `disposition`, and restate the operation-specific output shape at the end. Keep the same model revision, processor, image/question/policy inputs, KB pin, deterministic decoding and resource limits. Start a new paired development run over the entire cohort; do not splice results from V3 into the revised candidate. Check warmup and early stage evidence before continuing. No criterion is a formal deployment threshold.
