# Task 08.02 — Empirical Results, Paired Comparisons & Deployment Proposal

- **Owner:** Lê Hồ Đức Anh (`08.02`)
- **Branch:** `research/vlm-zero-shot` (base `integration/hybrid-cnn-vlm` @ `f520593d13bd7d85d6fa45aba70597fa255c3d67`)
- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`Windows-11-10.0.26200-SP0`, `Python 3.14.6`, `torch 2.13.0+cu126`, `transformers 5.14.1`)
- **Date:** 29/11/2026

---

## 1. H1 Handover & Native Tokenizer/Processor Confirmation (`AC-0802-04`)

Verified against `outputs/research/vlm/task08_04/kb_publication_manifest.json` (`SHA-256: 7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b`):
- **Canonical Mapping:** `d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c` (LF verified)
- **Breed KB (`breed-kb-v1`):** `baaa9742278ba30d27de6a73d31ac7b47f58f5b52ed171cb0f783f00d74b46f5`
- **Name Bank (`name-1`):** `c1bdfde5f1e809a3dcb55f0c0eaeceb8c612c7f57c6761c9def12a2e57174c30`
- **Morphology Bank (`morphology-v1`):** `776a9d566655c167b0b10f8d61f556802bb7c9545c1c0d143191659426cf6bfc`
- **Tokenization Audit:** **120/120** prompts match `prompt_tokenization_audit.json` (`committed_preview_mismatches: 0`), `name-1`: 9–13 tokens, `morphology-v1`: 16–39 tokens, 0 truncations (`limit=64`).

---

## 2. FG-CLIP 2 Security & `transformers 5.x` Compatibility (`AC-0802-02`)

- **Pinned Revision:** `qihoo360/fg-clip2-base` @ `430fbc8a912c86fd4de601381b6245a0edab22f0`
- **Pinned Custom `.py` Hashes:**
  - `configuration_fgclip2.py`: `a554895ce535aacb123cbca527376b8bf97186201f80130d4925b44895674187`
  - `modeling_fgclip2.py`: `190fd0710336a885b74a1a2b3a7054824cd095d28348833ff45f5c0a3458c2d1`
- **Compatibility Fix:** In `transformers==5.14.1`, `Fgclip2TextEmbeddings` registers `position_ids` with `persistent=False` (`longtext_len=196`), which causes an `IndexError` when `position_ids` is omitted under `walk_type="short"` (`max_position_embeddings=64`). `FgClip2Backend` passes explicit `position_ids = torch.arange(seq_len)` and enforces `verify_custom_code_snapshot()` before loading.

---

## 3. Pilot-30 & Validation-300 Results (`AC-0802-01`, `AC-0802-06`–`10`)

### 3.1 Pilot-30 (`Train-2400` subset, 1 image/class, disjoint from `Validation-300`)
- **E12-A:** Top-1 `83.33%`, Top-5 `100.00%`, Macro-F1 `0.7833`, warm p50 `46.04 ms`
- **E12-B:** Top-1 `73.33%`, Top-5 `96.67%`, Macro-F1 `0.6833`, warm p50 `39.70 ms`
- **E13-A:** Top-1 `86.67%`, Top-5 `100.00%`, Macro-F1 `0.8222`, warm p50 `48.17 ms`
- **E13-B:** Top-1 `73.33%`, Top-5 `100.00%`, Macro-F1 `0.6556`, warm p50 `44.99 ms`

### 3.2 Validation-300 (`N=300`, 30 classes × 10 images/class, 0 failures/abstentions)

| Exp | Model / Prompt | Top-1 Acc | Top-5 Acc | Macro-F1 | Warm p50 (ms) | Warm p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| **E4** | MobileNetV2 Frozen + CutMix (CNN) | **81.67%** | 98.67% | **0.8151** | **28.20** | **43.70** |
| **E12-A** | SigLIP 2 + Name (`name-1`) | 75.67% | 99.33% | 0.7481 | 51.07 | 85.00 |
| **E12-B** | SigLIP 2 + Morphology (`morphology-v1`) | 72.00% | 99.67% | 0.7039 | 63.38 | 154.68 |
| **E13-A** | FG-CLIP 2 + Name (`name-1`) | 70.67% | **100.00%** | 0.6913 | 46.35 | 98.50 |
| **E13-B** | FG-CLIP 2 + Morphology (`morphology-v1`) | 69.67% | 99.67% | 0.6803 | 45.59 | 61.91 |

---

## 4. Eight Registered Paired Comparisons (McNemar Exact + Holm `α=0.05` + 2000-rep Bootstrap 95% CI)

| Comparison | `a` (Both ✓) | `b` (1st ✓) | `c` (2nd ✓) | `d` (Both ✗) | Disagree | ΔTop-1 | 95% CI ΔTop-1 | McNemar `p` | Holm Sig? |
|---|---:|---:|---:|---:|---:|---:|---|---:|:---:|
| **E12-A vs E4** | 204 | 23 | 41 | 32 | 25.00% | -6.00% | [-10.67%, -1.33%] | 0.0328 | No (0.0100) |
| **E12-B vs E4** | 190 | 26 | 55 | 29 | 30.00% | -9.67% | [-14.67%, -4.67%] | 0.0017 | **Yes** |
| **E13-A vs E4** | 188 | 24 | 57 | 31 | 30.67% | -11.00% | [-16.00%, -6.00%] | 0.0003 | **Yes** |
| **E13-B vs E4** | 184 | 25 | 61 | 30 | 32.00% | -12.00% | [-17.00%, -7.00%] | 0.0001 | **Yes** |
| **E12-B vs E12-A** | 193 | 23 | 34 | 50 | 21.00% | -3.67% | [-8.33%, +0.67%] | 0.1849 | No |
| **E13-B vs E13-A** | 196 | 13 | 16 | 75 | 12.33% | -1.00% | [-4.33%, +2.33%] | 0.7111 | No |
| **E13-A vs E12-A** | 195 | 17 | 32 | 56 | 19.67% | -5.00% | [-9.00%, -1.33%] | 0.0444 | No (0.0125) |
| **E13-B vs E12-B** | 185 | 24 | 31 | 60 | 21.33% | -2.33% | [-6.67%, +2.00%] | 0.4188 | No |

---

## 5. Research Findings & E15 Deployment Proposal

1. **RQ-VLM-01 (Zero-shot VLM vs Supervised CNN E4):** Supervised E4 (`81.67%` Top-1, `0.8151` Macro-F1) outperforms all zero-shot VLM variants on Top-1 (`+6.00%` to `+12.00%`), while VLMs achieve higher Top-5 recall (`99.33%–100.00%` vs `98.67%`). Notably, `E12-A` disagrees with `E4` on `25.00%` of images and gets `23` images right where `E4` is wrong, providing meaningful complementary signal for the E15 Comparison panel.
2. **RQ-VLM-02 (Morphology vs Name Prompt Bank):** Adding morphology descriptions (`-B`) slightly *reduced* Top-1 compared to concise Name prompts (`-A`) on both encoders (`-3.67%` on SigLIP 2, `-1.00%` on FG-CLIP 2), though neither difference is statistically significant after Holm correction (`p=0.1849`, `p=0.7111`). Long morphological clauses can dilute breed-name token attention in fine-grained zero-shot matching.
3. **RQ-VLM-03 (SigLIP 2 vs FG-CLIP 2):** `SigLIP 2` (`E12-A`: `75.67%` Top-1, `0.7481` Macro-F1) outperformed `FG-CLIP 2` (`E13-A`: `70.67%` Top-1, `0.6913` Macro-F1) by `+5.00%` Top-1, while `FG-CLIP 2` achieved `100.00%` Top-5.
4. **E15 Deployment Profile Proposal:** Recommend **`E12-A` (`google/siglip2-base-patch16-224` @ `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` + `name-1`)** for E15 Comparison: highest VLM Top-1 (`75.67%`) and Macro-F1 (`0.7481`), zero custom-code risk (`trust_remote_code=False`), and `~51 ms` warm latency on RTX 4060.
