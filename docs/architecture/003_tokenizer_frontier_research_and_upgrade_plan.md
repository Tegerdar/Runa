# ADR-003: Frontier Tokenization Research, `runa_49k` Audit, and Upgrade Plan

* **Date:** 2026-12-08
* **Status:** Step 1 Complete (`EXP-002b` + `EXP-002c` verified; `R2_sp12` BPE selected for Step 2)
* **Related:** [ADR-001](001_training_plan_and_ablation_redesign.md) | [ADR-002](002_phase0b_data_pipeline_spec.md) | [EXP-001](../experiments/001_phase0_tokenizer_mix_vocab_ablation.md) | [EXP-002](../experiments/002_phase0_runa49k_production_tokenizer.md) | [EXP-002b](../experiments/003_phase0_tokenizer_regex_hygiene_ablation.md) | [EXP-002c](../experiments/004_phase0_tokenizer_indent_cap_ablation.md)

---

## 1. Executive Summary & Timing Window

In [ADR-002](002_phase0b_data_pipeline_spec.md), Stages 1–5 of the Phase 0B data pipeline (cross-source `datatrove` MinHash-LSH dedup, Latvian hygiene, 13-gram decontamination, `mdeberta-v3-base` quality scoring, and synthetic Latvian generation) operate purely on raw UTF-8 text. **Only Stage 6 (`06_build_domain_shards.sbatch`) tokenizes text into `RUNA0001` binary shards.**

Because neither Stage 6 sharding nor Phase 1–3 pretraining has started yet, **right now is the lowest-cost window to upgrade Runa's tokenizer**—once binary shards are written and `v0` begins, the vocabulary and pre-tokenizer must remain frozen.

This document synthesizes:
1. Late-2026 frontier lab tokenization practices (`GPT-6`, `Gemini 4`, `Gemma 4`, `Claude 5 / 5.5`, `DeepSeek-V4`, `Qwen 4`, `Kimi K3`, `GLM-5`, `Grok 4`, `Mistral Tekken`, `EuroLLM` / `OpenEuroLLM–TildeOpen`).
2. 2025–2026 tokenization research breakthroughs (`o200k` regex, `PickyBPE`/`Scaffold-BPE`, `Over-Tokenized Transformers`, `CoBPE`, `BLT`, `H-Net`, `T-FREE`).
3. A quantitative code & vocabulary audit of our current [runa_49k.json](../../data/tokenizer/runa_49k.json) and [tokenizer.py](../../src/runa/data/tokenizer.py).
4. A phased test-first upgrade plan starting with an offline CPU ablation (`EXP-002b`) before modifying any production files.

---

## 2. Late-2026 Frontier Lab Tokenizer Matrix

Every major production frontier lab in late 2026 continues to use **subword BPE or SentencePiece** rather than tokenizer-free raw-byte models. Innovation has centered on **pre-tokenization granularity**, **decoupled N-gram/per-layer input memory**, and **expanded agentic/reasoning special tokens**:

| Model Family (2025–2026) | Vocab Size | Algorithm / Backend | Digits & Regex Strategy | Frontier Lesson Relevant to Runa |
| :--- | ---: | :--- | :--- | :--- |
| **OpenAI `GPT-6` / `GPT-5.x`** | `200,019` → **`201,088`** | Tiktoken Byte-Level BPE (`o200k_base` / `o200k_harmony`) | Case-aware `camelCase` Unicode classes (`\p{Lu}`/`\p{Ll}`/`\p{M}`), `\p{N}{1,3}` | Rewrote `cl100k` regex to fix `camelCase`, combining marks (`\p{M}`), and unstable whitespace splits; `o200k_harmony` added **~1,070 special tokens** for native tool-use, schemas, and agent control. |
| **Google `Gemini 4` / `Gemma 4`** | **`256k–262,144`** *(distilled/small down to `65,536`)* | SentencePiece (Unigram / BPE) | Single-digit split, whitespace-as-symbol (`_`) | **Gemma 4 E2B/E4B** introduces **Per-Layer Embeddings (PLE)**—injecting layer-specific token lookups outside core matrix FLOPs to punch above active parameter size. |
| **Anthropic `Claude 5 / 5.5`** *(introduced in Opus 4.7)* | Undisclosed *(compact/specialized)* | Proprietary BPE-family | Finer-grained syntax & symbol splits | **Deliberately accepted ~30–35% (up to ~41%) MORE tokens** on identical text compared to legacy Claude—trading raw compression for cleaner code syntax, JSON, symbols, math, and non-Latin fidelity. |
| **DeepSeek `V4` / `V4.1-Flash`** | **`128,000`** | Byte-Level BPE | Fine-grained digits, FIM/reasoning/agentic tokens | Kept a lean 128k output vocab and offloaded static memorization into **Engram** (canonicalized multi-head $N$-gram hash tables, offloadable to CPU DRAM). |
| **Alibaba `Qwen 4`** *(`Qwen4-35B-A3B`)* | **`248,320`** | Tiktoken-lineage Byte-Level BPE | Single-digit `\p{N}`, strict newline/indent isolation | Added **20.5B Per-Layer N-gram Embeddings (PLE)**—a 10M-entry bigram/trigram lookup table in shallow layers alongside the core MoE. |
| **Moonshot `Kimi K3` / `K2.5`** | **`160,000`** | Tiktoken-based BPE | Multilingual + long-context code & tool tokens | Heavy budget for programming syntax and agentic tool execution over 128K–256K horizons. |
| **Z.ai `GLM-5`** | **`154,880`** | Byte-Level BPE | Bilingual + structured output & tool-calling tokens | Optimized for bilingual compression and function-calling control tokens. |
| **xAI `Grok 4`** | **`131,072`** | Byte-Level BPE | Compact 128k-class BPE | Tuned for 1M+ context windows without 250k LM-head overhead. |
| **Mistral `Tekken`** | **`131,072`** *(up to `150k` slots)* | Tiktoken Byte-Level BPE | `o200k`-class `\p{Lu}`/`\p{Ll}`/`\p{M}` + **single-digit `\p{N}`** | Switched from SentencePiece to Byte-Level BPE with case-aware regex for code + European languages. |
| **EU Specialists (`EuroLLM` / `OpenEuroLLM–TildeOpen`)** | `128,000` / `262,144` | SentencePiece BPE + byte fallback | Optimized across 24+ EU languages | `EuroLLM` achieves ~`2.21` LV fertility; `OpenEuroLLM` scaled to `256k` for all EU scripts. Runa's `49k` already beats both on Latvian (`1.616` holdout fertility). |
| **Small Models (`Qwen3-0.6B`, `Gemma 3-1B`, `SmolLM3-3B`, `OLMo 2/3`)** | `100k–256k` | Inherited large-model vocabs | Inherited | **Severe SLM embedding tax:** in `Qwen3-0.6B` (`151,936`) and `Gemma 3-1B` (`~256k`), embeddings consume **26–30%** of BF16 weights and **57–60%** under 4-bit quantization. |

### Core Architectural Convergence
ByteDance Seed's **Over-Tokenized Transformers** (ICML 2025) demonstrated a log-linear loss improvement from scaling a multi-gram **input** vocabulary while keeping the **output** LM-head compact—a principle realized in production by **DeepSeek-V4 Engram**, **Qwen 4 N-gram PLE**, and **Gemma 4 PLE**.

For Runa (`300M–1B` active parameters + **Engram**), this validates keeping a compact `uint16`-compatible output vocabulary (`49,152` or `65,536`) rather than adopting `128k–262k` vocabularies that bloat the softmax head and double shard storage (`uint32`).

---

## 3. 2025–2026 Tokenization Methods & Interaction with Runa

| Paradigm | Core Mechanism | Fit for Runa (`LV + EN + Code + Engram`) |
| :--- | :--- | :--- |
| **`o200k` / `Tekken` Case-Aware Regex + Hygiene Guards** | Splits `camelCase`/`PascalCase` (`\p{Lu}`, `\p{Ll}`), bundles combining marks (`\p{M}`), tightens punctuation prefix attachment, caps whitespace & `max_token_length` (`24` bytes for ByteLevel Latvian compounds). | **High fit (drop-in).** Directly fixes punctuation-fused words, shattered `camelCase`, 46-space whitespace tokens, and ASCII dividers while preserving 100% `tokenizers`/`vLLM`/Engram compatibility. |
| **PickyBPE / Scaffold-BPE** | Prunes intermediate "stepping-stone" BPE tokens during training (`Intersection over Self` in PickyBPE; threshold-free dynamic pruning in Scaffold-BPE). | **High fit (ablation candidate).** Frees dead/undertrained vocab slots inside the same `49k`–`65k` budget. |
| **ByteLevel Unigram LM** | Probabilistic top-down vocabulary pruning via EM over UTF-8 byte-level pre-tokens. | **Medium fit (ablate in `EXP-002b`).** Worth checking against BPE on Latvian inflection/stem consistency, provided `1.0000` roundtrip holds. |
| **Vocab Scaling under Overtraining (Tao et al., NeurIPS 2024)** | Optimal vocab size shifts upward when models are heavily overtrained (`50B–150B+` tokens on `300M–1B` active params). | **Re-test `49,152` vs `65,536` (both `uint16`).** In [EXP-001](../experiments/001_phase0_tokenizer_mix_vocab_ablation.md), `65k` looked sparse partly due to a `40 MB` raw pool; re-checking on a cleaner `1–2 GB` Phase 0B pool is warranted. |
| **CoBPE (*More Than Words*, Reif et al., COLM / arXiv:2610.05597, Oct 2026)** | Factors tokens into **lexical base tokens** + small reusable **surface modifiers** (leading space, capitalization, punctuation, common prepositions/articles), composed in embedding space and predicted jointly (`~30%` shorter sequences, `+1.2` avg score at `780M–1.3B`). | **Defer as post-`v1` research spoke.** Directly targets Runa's leading-space/punctuation surface duplication, but requires custom compositional input/output heads incompatible with drop-in `vLLM`/`llama.cpp` serving. |
| **SuperBPE / BoundlessBPE** | Cross-whitespace merging into multi-word "superwords" (`20–33%` fewer English tokens). | **Skip.** Cross-lingual 2025–2026 evals show cross-whitespace merges can underperform standard BPE on heavily inflected languages (similar to Latvian), and multi-word tokens fragment Engram's canonical 2/3-gram sharing across inflections. |
| **Tokenizer-Free: BLT, H-Net / H-Net++, T-FREE** | Entropy-based dynamic byte patches (BLT), learned Mamba-2 chunk routers (H-Net), or sparse character-triplet activations (T-FREE). | **Skip for Runa `v0–v3`.** Incompatible with token-ID Engram tables, penalizes small-model MFU, and breaks standard inference engines. |

---

## 4. Quantitative Audit of Current `runa_49k.json`

Inspecting [tokenizer.py](../../src/runa/data/tokenizer.py) and the trained artifact `data/tokenizer/runa_49k.json` (`49,152` vocab, `EXP-002`) reveals strong Latvian fundamentals alongside six concrete defects:

### What Works Well (Preserve)
* **Latvian Compression & Vocab Efficiency:** `1.616` holdout fertility (`4.929 B/tok`) vs. `Qwen4` (`2.833`) and `EuroLLM` (`~2.21`), fitting cleanly in `uint16` (`50.33M` tied emb at `d=1024`).
* **Single-Digit Splitting (`\p{N}`):** Aligns with DeepSeek / Qwen / Gemma 4 / Tekken best practice for arithmetic consistency (`1234567890` → 10 digit tokens).
* **Byte-Weighted Sampling + NFC + Diacritic-Preserving Engram:** `-21.6%` canonical reduction (`49,152 → 38,535`) with zero minimal-pair collisions.

### Six Weaknesses Found in `runa_49k.json`

1. **Outdated `cl100k`-style regex breaks `camelCase` and fuses punctuation to words** (`LATVIAN_PRETOKENIZER_PATTERN` in [tokenizer.py](../../src/runa/data/tokenizer.py#L27-L35)):
   * `[^\r\n\p{L}\p{N}]?\p{L}+` allows **any** single punctuation character to fuse onto the following word and lacks `\p{Lu}`/`\p{Ll}`/`\p{M}` boundaries:
     * `"        hiddenStates = self.rotaryEmbedding(queryStates, keyStates)"` → `['       ', ' hidden', 'St', 'ates', ' =', ' self', '.', 'rot', 'ary', 'Em', 'b', 'edding', '(', 'query', 'St', 'ates', ',', ' key', 'St', 'ates', ')']`
     * `"    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:"` → `['   ', ' def', ' forward', '(self', ',', ' input', '_ids', ':', ' tor', 'ch', '.T', 'ensor', ')', ' ->', ' tor', 'ch', '.T', 'ensor', ':']`
   * **`1,458` punctuation-attached word tokens** (`~3.0%` of the entire vocabulary!) exist in `runa_49k.json` (e.g., `(self`, `.assert`, `.gada`, `_id`, `.assertEqual`, `.assertEqualAndEqualSign`).
   * **Hidden Engram damage:** [canonicalize_token_lv](../../src/runa/data/tokenizer.py#L82-L89) strips whitespace, *not* punctuation, so `(self`, ` self`, and `.self` (or `.gada` and ` gada`) map to disjoint Engram canonical IDs.
2. **Web-scraping junk & unbounded whitespace/divider tokens (no `max_token_length`, raw Phase 0 data):**
   * **`51` pure-whitespace tokens longer than 4 spaces**, reaching **46 consecutive spaces** in one token, while standard 4-space Python indents split awkwardly as `['   ', ' def']`.
   * **`12` giant divider/identifier tokens (`>20` chars)** such as `############################################################################`, `================================================================`, `----------------------------------------`, and `.assertEqualAndEqualSign`.
   * **`306` Cyrillic/non-Latin tokens** leaked in from un-hygiene-filtered `FineWeb-2` web pages.
   * **Preserving legitimate Latvian words:** Auditing long alphabetic tokens in `runa_49k.json` shows `363` valid tokens `>= 16` UTF-8 bytes up to `22` UTF-8 bytes (`' transportlīdzekļiem'`, `' energoefektivitātes'`, `' vairumtirdzniecības'`). Any `max_token_length` guard on ByteLevel tokens must be at least **`24`** (UTF-8 bytes) so long Latvian compounds are never truncated.
3. **Under-provisioned special tokens (`8` slots only):** [phase0_data.yaml](../../configs/phase0_data.yaml#L7-L15) reserves only `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|im_start|>`, `<|im_end|>`, and 3 FIM tokens—leaving zero headroom for Phase 4 reasoning (`<|think|>`/`<|/think|>`), tool-calling (`<|tool_call|>`/`<|/tool_call|>`/`<|tool_response|>`/`<|/tool_response|>`), role/doc markers, or future reserved slots without resizing embeddings later.
4. **Start-of-string leading-space asymmetry:** `"māja mājas mājai māju mājā mājām mājās"` tokenizes as `['m', 'āja', ' mājas', ' mājai', ' māju', ' mājā', ' mājām', ' mājās']`. Sentence-initial `"māja"` splits while space-prefixed `" māja"` is whole, breaking unigram/bigram Engram sharing at sentence starts.
5. **`49,152` vs `65,536` needs re-validation on cleaner Phase 0B data:** Once trained on `1–2 GB` of deduplicated, hygiene-filtered Phase 0B data (with `min_frequency >= 5`), `65,536` (`uint16`, multiple of 128) may achieve strong utilization without the noisy tail seen on `40 MB` raw data.
6. **Unpruned intermediate BPE "scaffold" tokens:** Standard `BpeTrainer` retains intermediate merge stepping-stones that appear 0 times or rarely in final tokenized text.

---

## 5. Phased Upgrade Plan

### Step 1 — Offline CPU Ablation (`EXP-002b`, No Production Edits)
Implement a standalone ablation module (`src/runa/data/ablate_tokenizer_v2.py`) tested on the cached `data/ablation_pool` (`40 MB` `lv70_en20_code10` + `2,000` disjoint val docs) comparing:
* **`R0` (Baseline):** `LATVIAN_PRETOKENIZER_PATTERN`, `49,152`, `min_freq=2`, `max_token_length=None`, `8` special tokens.
* **`R1` (`o200k` regex):** Case-aware `\p{Lu}`/`\p{Ll}`/`\p{M}` + `\p{N}` + optional leading punctuation `[^\r\n\p{L}\p{N}]?`.
* **`R2` (Clean regex):** Case-aware `\p{Lu}`/`\p{Ll}`/`\p{M}` + `\p{N}` + **space-only prefix ` ?`** + capped punctuation `{1,4}` + capped spaces `{1,4}` & newlines `{1,2}`.
* **`R2` + Hygiene Guards + 64 Special Slots:** `min_freq=5`, `max_token_length=24`, `64` special tokens (`bos`/`eos`/`pad`/`unk`/chat/FIM/think/tool/reserved).
* **`R2` + Hygiene + Unigram LM (`49,152`)** vs. **BPE (`49,152`)** vs. **BPE (`65,536`)**.

Evaluate on a **6-metric scorecard** (applying the `Claude 5` + `DeepSeek-V4` lesson—never optimize `B/tok` blindly):
1. Domain-split held-out `B/tok`, `LV fertility`, `Weighted Pretraining B/tok`, and `1.0000` roundtrip.
2. Code `camelCase` / syntax / JSON / Latvian minimal-pair qualitative probes.
3. Vocab hygiene counts (`punct_attached_words`, `multi_space_gt4`, `max_space_len`, `divider_gt20`, `long_alpha_ge16b`, `partial_utf8`, `non_latin_script`).
4. Engram canonical IDs, `%` collapse, minimal-pair disjointness, and cross-context consistency (`(self` vs ` self` vs `.self`; `2026.gada` vs ` gada`).
5. Held-out vocab utilization and `train_unused_tokens` (0-occurrence "scaffold/dead" tokens on the training corpus itself).
6. CPU training wall time.

### Step 2 — Production Retrain Before Phase 0B Stage 6 Sharding
`EXP-002b` and `EXP-002c` established **ByteLevel BPE with `R2_sp12` (`make_r2_pattern(12)`), `min_frequency >= 5`, `max_token_length = 24`, and `64` (or `128`) reserved special tokens** as the winning recipe (rejecting `ByteLevel Unigram` and avoiding unnecessary `PickyBPE` complexity since unused BPE tokens were only `0.48%`). Before Stage 6 sharding:
1. Update [tokenizer.py](../../src/runa/data/tokenizer.py) and [phase0_data.yaml](../../configs/phase0_data.yaml) (with `R2_sp12`, `max_token_length=24`, `min_frequency >= 5`, and **64 or 128 reserved special tokens**).
2. Train the final Phase 0B production tokenizer on **`1–2 GB` of Stage 2–4 cleaned Phase 0B data** (deduplicated + hygiene-filtered LV web + LV Wiki + `lv_synth` + `en_edu`/`en_dclm` + `code_stack_edu`/`code_starcoder`), re-checking `49,152` vs `65,536` (`uint16`) utilization.
3. Freeze the resulting tokenizer for Stage 6 (`06_build_domain_shards.sbatch`) and all Phase 1–4 runs.

### Step 3 — Keep / Skip / Defer Summary
* **Keep:** Byte-Level BPE (unless Unigram cleanly wins `EXP-002b` with 100% lossless roundtrip), `NFC`, single-digit `\p{N}`, byte-weighted `70/20/10`, `uint16` (`49,152` or `65,536`), and diacritic-preserving Engram canonicalization.
* **Skip:** `128k–262k` vocabs, `SuperBPE`/`BoundlessBPE`, `BLT`/`H-Net`/`T-FREE`.
* **Defer (post-`v1` research):** `CoBPE` compositional embedding/output head as an isolated research experiment.
