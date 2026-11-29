# Task 08.02 — H1 Confirmation, Security Gate & Synthetic Pilot Proposal

- **Owner:** Lê Hồ Đức Anh (`08.02`)
- **Branch:** `research/vlm-zero-shot` (synced from `integration/hybrid-cnn-vlm` @ `f520593d13bd7d85d6fa45aba70597fa255c3d67`)
- **Date:** 29/11/2026

---

## 1. H1 Handover & Native Tokenizer/Processor Confirmation (`AC-0802-04`)

Verified against `outputs/research/vlm/task08_04/kb_publication_manifest.json` (`SHA-256: 7adcb27532c50dfe6e1896517071133a02b1a9593acbd1e168c4d0c066c5449b`):
- **Canonical Mapping (`data/metadata/class_mapping.json`):** `d86b3a3a232babea289070299727d20d56b8f1607593ce1aaf8b174465690c3c` (LF verified)
- **Breed KB (`breed-kb-v1`):** `baaa9742278ba30d27de6a73d31ac7b47f58f5b52ed171cb0f783f00d74b46f5`
- **Name Bank (`name-1`):** `c1bdfde5f1e809a3dcb55f0c0eaeceb8c612c7f57c6761c9def12a2e57174c30`
- **Morphology Bank (`morphology-v1`):** `776a9d566655c167b0b10f8d61f556802bb7c9545c1c0d143191659426cf6bfc`
- **Tokenization Audit (`prompt_tokenization_audit.json`):** `a8df7ce60a60dcfd777e6e5fea31ee1825dd0e1250a5a404256772573e550df5`

Running `scripts/evaluate_vlm_zero_shot.py verify-h1` with `trust_remote_code=False` confirmed **120/120** prompts match the committed preview (`committed_preview_mismatches: 0`):
- **SigLIP 2 (`google/siglip2-base-patch16-224` @ `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`):** `SiglipProcessor` (`GemmaTokenizer` fast + `SiglipImageProcessor`), `name-1`: 9–13 tokens, `morphology-v1`: 16–39 tokens, 0 truncations (`limit=64`).
- **FG-CLIP 2 (`qihoo360/fg-clip2-base` @ `430fbc8a912c86fd4de601381b6245a0edab22f0`):** `Siglip2Processor` (`GemmaTokenizer` fast + `Siglip2ImageProcessor`), `name-1`: 9–13 tokens, `morphology-v1`: 16–39 tokens, 0 truncations (`limit=64`).

---

## 2. SigLIP 2 Technical Feasibility & Synthetic Benchmark (`AC-0802-01`, `AC-0802-03`, `AC-0802-10`)

Measured on `NVIDIA GeForce RTX 4060 Laptop GPU` (`Windows-11-10.0.26200-SP0`, `Python 3.14.6`, `torch 2.13.0+cu126`, `transformers 5.14.1`, `float32`, `trust_remote_code=False`) using synthetic in-memory `ValidatedRgb` (`224×224`, `outputs/research/vlm/task08_02/synthetic_feasibility_benchmark.json`):
- **Score semantics:** `ScoreType.LOGIT` (`dot(l2(img), l2(txt)) * exp(logit_scale) + logit_bias`), `calibrated=False`, deterministic tie-break by ascending `class_id`.
- **E12-A (`name-1`):** cold `63,582.85 ms` (includes initial model load), warm p50 `37.73 ms`, warm p95 `46.79 ms`.
- **E12-B (`morphology-v1`):** cold `138.93 ms` (text cache build + first forward, model resident), warm p50 `39.66 ms`, warm p95 `47.74 ms`.
- **Cache & Memory:** Text-embedding cache `70 hits / 2 misses`; RAM RSS `534.72 MiB → 1,519.85 MiB`; Peak CUDA VRAM `1,507.58 MiB`.

---

## 3. FG-CLIP 2 Custom-Code Security Audit & Blocker (`AC-0802-02`)

- **Model & Revision:** `qihoo360/fg-clip2-base` @ `430fbc8a912c86fd4de601381b6245a0edab22f0`
- **Custom Python files in repo:**
  - `configuration_fgclip2.py` (`13,267` bytes, `SHA-256: a554895ce535aacb123cbca527376b8bf97186201f80130d4925b44895674187`)
  - `modeling_fgclip2.py` (`60,139` bytes, `SHA-256: 190fd0710336a885b74a1a2b3a7054824cd095d28348833ff45f5c0a3458c2d1`)
- **Static AST findings:** Uses standard `torch`, `torchvision.ops.roi_align`, `transformers`, `numpy`, `math`, `warnings`, `dataclasses`. No `os`, `subprocess`, `socket`, `urllib`, `eval`, or `exec` imports detected. Note `config.json` maps `AutoModelForCausalLM` (not `AutoModel`) to `Fgclip2Model`.
- **Enforcement:** `src/vlm/zero_shot.py` enforces `trust_remote_code=False` by default and requires an explicit `CustomCodeApproval` pinning every `.py` SHA-256 via `verify_custom_code_snapshot()`. `E13-A/B` remains **`BLOCKED`** (`MODEL_UNAVAILABLE`) pending leader security approval.

---

## 4. Proposed Pilot Scope & Protocol Lock Request (`AC-0802-05`)

1. **Pilot Scope:** 30 images from `Train-2400` (1 image/breed, disjoint from `Validation-300` and `Official Test`) to verify real-image preprocessing and scoring sanity.
2. **Staged Protocol Lock:**
   - **E12-A/B:** `google/siglip2-base-patch16-224` @ `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`, `float32`, `cuda`, lowercase, `padding="max_length"`, `max_length=64`, `ScoreType.LOGIT`, `calibrated=false`.
   - **E13-A/B:** Pending leader security approval for `configuration_fgclip2.py` and `modeling_fgclip2.py` at `430fbc8a912c86fd4de601381b6245a0edab22f0`.
   - **Formal Evaluation (`Validation-300`):** Blocked until `formal_evaluation_authorized: true` and Staged Protocol Lock is signed.
