# ADR-001: Engram-First Training Plan, Ablation Redesign, and Gap Remediation

* **Date:** 2026-12-08
* **Status:** Accepted
* **Context:** Transitioning from Phase 0 ([EXP-000 tokenizer benchmark](../experiments/000_phase0_tokenizer_benchmark.md) and [phase0_data.yaml](../../configs/phase0_data.yaml)) into Phase 1–4 model architecture, data scaling, pretraining, and post-training.
* **Key Resource Assumption:** **Effectively unlimited GPU hours** (L40S / A100 / H200). Consequently, **clean Latvian data quality, unconfounded ablation isolation, and inference/training efficiency (BPB vs. MFU)**—not raw compute hours—are the binding constraints.

---

## 1. Executive Summary

The original [ROADMAP.md](../../ROADMAP.md) ordered architectural mechanisms as a single cumulative chain (`v0 → +MLA → +DiffAttn → +Looped → +Engram`). That sequence buried Runa's highest-upside Latvian mechanism (**Engram**) at the very end behind three attention/depth changes that can confound it or penalize MFU prematurely.

This record establishes four decisions:

1. **Reorder to Engram-First Hub-and-Spoke → Composition (`v0 → v1 (+Engram) → independent spokes v2a/v2b/v2c → v3 flagship`)** instead of a strictly cumulative ladder.
2. **Enforce strict interaction contracts** across Engram, Recurrent Depth (`Looped`), `DiffAttn (v2)`, `MLA`, `Muon + AdamW`, and packed-sequence boundaries.
3. **Close five structural gaps** in the original plan—most critically Latvian corpus overlap, Wikipedia epoch blowup, missing domain/linguistic/retrieval evals, unspecified pretraining mechanics, and the absence of a post-training phase—by spending GPU abundance on data quality, synthetic Latvian amplification, cleaner ablations, and overtraining.
4. **Add Phase 4 (SFT & Alignment)** so the final checkpoint becomes a usable Latvian-native SLM rather than stopping at a raw base model.

---

## 2. Why We Changed the Training & Ablation Order

### Old Linear Chain vs. New Hub-and-Spoke Matrix

| Rung | Old Order | New Order (Engram-First Hub-and-Spoke) | Primary Role |
| :--- | :--- | :--- | :--- |
| `v0` | Dense Baseline | **Dense Baseline** (`RMSNorm`, `RoPE`, `QK-Norm`, `GQA`, `SwiGLU`, WSD, Muon+AdamW) | Clean iso-FLOP reference |
| `v1` | `+MLA` | **`v0 + Engram`** (first architectural bet + canonicalization/N-gram/placement sub-ablations) | Offload Latvian morphology & static facts into $O(1)$ lookup |
| `v2a` | `+DiffAttn` (on top of MLA) | **`v0 + Engram + Looped`** (spoke 1: static memory + recurrent depth) | Test compositional depth without starving static memory |
| `v2b` | `+Looped` (on top of MLA+DiffAttn) | **`v0 + DiffAttn (v2)`** (spoke 2: noise-cancelling attention) | Isolate attention denoising & long-context retrieval gain vs. MFU |
| `v2c` | `+Engram` (last) | **`v0 + MLA`** and **`v0 + Engram + Looped + MLA`** (spoke 3: KV compression) | Isolate KV-cache savings where they matter (long context / multi-loop) |
| `v3` | — | **Flagship Composition** → multi-scale confirmation (`150M–300M` → `500M–1B+`) | Combine **only** mechanisms that clear the BPB + capability + MFU Pareto bar |

### Rationale for Each Change

1. **Why Engram goes first for Latvian (`v1`):**
   * [EXP-000](../experiments/000_phase0_tokenizer_benchmark.md#L78-L87) showed that our Latvian-first BPE splits inflected forms cleanly along stem + grammatical suffix boundaries (`gaid`+`āms`, `main`+`īgs`, `māko`+`ņu`, `loc`+`ījumi`).
   * A standard 300M–1B dense Transformer spends early layers reassembling recurring subword stem-suffix pairs and memorizing local collocations. Engram's hashed $N$-gram tables (`2-gram` + `3-gram`) convert that local morphological composition and static phrase lookup into an $O(1)$ operation in early layers, freeing attention/MLP compute for syntax, cross-sentence coherence, and reasoning.
   * Putting Engram at `v1` lets us run dedicated sub-ablations immediately: **diacritic-preserving canonicalization** (`build_engram_canonical_map` in [tokenizer.py](../../src/runa/data/tokenizer.py#L102-L132), which achieved a `-21.9%` vocabulary collapse from `32,768` to `25,581` canonical IDs while preserving all 11 Latvian diacritics) vs. raw token IDs, `2-gram` vs. `2+3-gram`, table size/head budget, and insertion layer choice.
2. **Why MLA must not be `v1`:**
   * MLA is primarily a **KV-cache and serving memory optimization**, not a guaranteed BPB improvement at 150M–300M active scale and `2k–4k` context. At small scales, GQA already has a compact KV cache, while MLA's low-rank projections and decoupled RoPE can reduce MFU or slightly hurt BPB.
   * Building `DiffAttn`, `Looped`, and `Engram` on top of `+MLA` risks dragging every downstream experiment through an unverified MFU/quality tax and confounding whether a regression came from the new mechanism or from MLA.
3. **Why Looped should be tested *with* Engram (`v2a`), not before it:**
   * Recurrent depth (`prelude → looped core × R → coda`) increases effective depth at fixed FLOPs by reusing weights across $R$ iterations, which lowers the count of unique static-memorization parameters relative to a non-looped iso-FLOP dense model.
   * Testing Looped *without* Engram penalizes Looped for lacking static memory capacity. Pairing `v0 + Engram + Looped` lets Engram absorb static Latvian vocabulary/world facts while the shared core focuses on iterative computation.
4. **Why unlimited GPU hours change the optimal experimental design:**
   * With scarce compute, teams stack mechanisms greedily and hope nothing interacts poorly. With abundant GPU hours, we can afford clean **hub-and-spoke isolation**, **pairwise synergy tests**, and **multi-scale validation** (`150M–300M` → `500M–1B+`) before committing to the flagship run.

---

## 3. How Everything Combines: Synergies, Placement Rules & Friction Points

### 3.1 Engram + Latvian Morphology
* **Mechanism:** Canonicalize token IDs via [canonicalize_token_lv](../../src/runa/data/tokenizer.py#L82-L89) (NFC normalize, strip outer whitespace, lowercase) while strictly preserving `ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž` so minimal pairs (`māja`/`maja`, `zāle`/`zale`, `kā`/`ka`, `šis`/`sis`, `lācis`/`lacis`) never hash-collide.
* **Effect:** Context-gated $N$-gram embeddings inject immediate lexical/morphological priors into early hidden states, reducing the number of Transformer layers spent on local subword reconstruction.

### 3.2 Engram + Looped (Recurrent Depth)
* **Synergy:** Engram supplies large, cheap $O(1)$ static memory; Looped supplies elastic depth and multi-step reasoning without bloating active matrix parameters.
* **Hard Placement Rule:** **Engram tables MUST reside in the fixed `prelude` (or fixed early pre-loop layers / loop iteration `r = 0` only)—never inside every loop iteration.** Because Engram keys depend purely on static input token $N$-grams, running Engram inside every loop step wastes HBM bandwidth re-fetching identical entries $R$ times.
* **Looped Training Stability Protocol:**
  * Inject the initial token/prelude representation (or residual anchor) into each loop iteration so deep iterations do not drift away from input conditioning.
  * Use sandwich normalization (`RMSNorm` pre-norm + post-norm inside the looped block) and optional step embeddings to distinguish iteration $r \in \{0, \dots, R-1\}$.
  * Ablate fixed $R$ vs. randomized loop counts during training, and full BPTT vs. truncated BPTT (trading gradient memory vs. multi-step credit assignment).

### 3.3 MLA + Looped
* **Synergy:** Looping a core block $R$ times multiplies a naive GQA KV cache by $R\times$ during autoregressive decoding. MLA compresses each loop's KV state into a low-rank latent vector, keeping multi-loop KV memory practical for long contexts.
* **Ablation to run in `v2c`:** Compare per-loop latent KV caches against KV-sharing across selected loop steps so we measure exact BPB vs. KV-bytes/token trade-offs.

### 3.4 DiffAttn (v2) + MLA / FlashAttention
* **Clean implementation path:** DiffAttn v2 maps cleanly onto standard GQA FlashAttention kernels by doubling the query heads (`2 × n_q_heads` sharing KV heads) and subtracting paired attention outputs (`out_1 - lambda * out_2`) after SDPA, avoiding custom CUDA kernels and per-head `GroupNorm` overhead.
* **Kernel friction with MLA:** MLA's decoupled RoPE commonly produces non-power-of-2 head dimensions (`d_nope + d_rope`, e.g., `128 + 64 = 192`), which forces padding or slower FlashAttention paths. Combined with small-model kernel-launch overhead on H200, stacking `MLA + DiffAttn + Looped` can become memory-bandwidth or launch-bound unless micro-batches are large and `torch.compile` fuses elementwise ops effectively. That is why `v2b` (`+DiffAttn`) and `v2c` (`+MLA`) are tested as separate spokes first.

### 3.5 Hybrid Optimizer Rules (Muon + AdamW + Engram)
Each parameter class has distinct optimization geometry:
* **Muon:** Apply **only** to 2D hidden Transformer weight matrices (attention projections, MLP projections).
* **Standard AdamW (with weight decay):** Apply to token input embeddings, LM head, 1D norms/biases, and scalar gates/lambdas (such as DiffAttn $\lambda$).
* **Dedicated Engram AdamW Parameter Group (`weight_decay = 0.0`):**
  * **Critical rule:** Engram hash-table rows are accessed sparsely per batch. Applying standard decoupled weight decay (`wd = 0.1`) shrinks unvisited Latvian $N$-gram buckets every optimizer step, progressively erasing rare-word and morphological memories.
  * Isolate Engram lookup tables in an AdamW group with **`weight_decay = 0.0`** and an elevated learning rate (typically `3×–5×` base LR, tuned in `v1`).

### 3.6 Document Packing & Boundary Hygiene
* **Engram $N$-gram Boundary Reset:** Packed training sequences concatenate multiple documents separated by `<|eos|>` / `<|bos|>`. Hashing must reset at document boundaries—masking any $N$-gram window that crosses `<|eos|>` or `<|bos|>`—so the end of one Latvian article and the start of an unrelated article never pollute hash buckets.
* **Intra-Document Causal Attention Masking:** Use `FlexAttention` or varlen FlashAttention document masks so attention never leaks across `<|eos|>` boundaries inside packed batches.

---

## 4. What Was Lacking & How We Solve Each Gap

| # | Gap Identified | Why It Matters | Concrete Solution (Leveraging Unlimited GPU Hours) |
| :--- | :--- | :--- | :--- |
| **1** | **Latvian Data Ceiling, Cross-Source Overlap & Wikipedia Epoch Blowup** | `FineWeb-2`, `HPLT`, `CulturaX`, and `MADLAD-400` overlap heavily. Latvian Wikipedia is small (~30M–50M tokens); keeping a flat `0.10` weight from [phase0_data.yaml](../../configs/phase0_data.yaml#L33-L38) over a 20B–100B+ pretraining run would repeat Wikipedia **20–100+ epochs** and cause severe memorization/overfitting. | 1. **Cross-source exact + MinHash/LSH deduplication** across all Latvian corpora before sharding.<br>2. **GPU-accelerated quality filtering:** Train/run a fast classifier + LLM-as-judge scorer on GPU to remove SEO spam, boilerplate, and broken machine translation.<br>3. **Synthetic Latvian data amplification:** Use strong open LLMs on GPU to generate `10B–30B+` tokens of clean Latvian STEM, Q&A, reasoning traces, code explanations, and rephrased educational text—verified for natural grammar and intact diacritics.<br>4. **WSD two-stage data schedule:** Train Stable on broad deduplicated web + EN + code + synthetic; reserve Latvian Wikipedia (hard-capped at **≤3–4 total epochs**), OPUS `EN↔LV`, and top-scored educational/synthetic Latvian data for **WSD Decay (cooldown)**—branching multiple cooldown data mixes cheaply from the same Stable checkpoint.<br>5. **Explicit token budgets:** `3B–10B` tokens per Phase 2 ablation rung; `50B–150B+` tokens for Phase 3 flagship overtraining. |
| **2** | **Confounded Linear Ablations & Incomplete Metric Ledger** | Chaining 4 unverified mechanisms hides interactions. Tracking only BPB + `tokens/sec` ignores total RAM/HBM footprint (Engram tables) and inference memory (`KV cache`). | Replace linear ladder with the **Hub-and-Spoke Matrix** (`v0 → v1 → v2a/v2b/v2c → v3`), validate winning architecture at multiple scales (`150M–300M` → `500M–1B+`), and require a full **Efficiency Ledger** per run: `active_params`, `total_params` (incl. Engram), `KV_cache_bytes/token`, `FLOPs/token`, `tokens/sec`, `MFU`, and `BPB`. |
| **3** | **Evaluation Blind Spots** | Belebele (`lvs_Latn`) 4-choice accuracy can sit near ~25% random noise at small budgets. Short-context aggregate BPB cannot test DiffAttn/MLA retrieval or Engram diacritic sensitivity. | Build a multi-signal eval suite:<br>1. **Domain-split validation BPB:** LV web, LV Wikipedia, EN FineWeb-Edu, Python code, and long-context (`4k`/`8k`) held-out splits.<br>2. **Latvian diacritic & morphology probes:** Minimal-pair perplexity (`māja`/`maja`, `zāle`/`zale`, `kā`/`ka`) and case-agreement/inflection probes.<br>3. **Synthetic retrieval / passkey / NIAH probes** to directly measure DiffAttn and MLA.<br>4. **Downstream benchmarks:** Belebele (`lvs_Latn`), FLORES (`EN↔LV`), and Global-MMLU / XNLI. |
| **4** | **Unspecified Pretraining Mechanics** | Missing specs for context-length curriculum, Looped training protocol, document masking, and `bf16`/`fp8` stability guards. | Pin explicit defaults:<br>1. **Context curriculum:** Train Stable mostly at `seq_len = 2048` for peak MFU, then extend to `4096`/`8192+` (with RoPE `theta` scaling) in late Stable + Cooldown.<br>2. **Looped spec:** Prelude Engram placement, step injection, sandwich norms, fixed vs. randomized `R`, BPTT depth ablation.<br>3. **Packing hygiene:** Intra-document causal attention masks + Engram boundary resets.<br>4. **Numerical stability:** `QK-Norm`, optional router/output z-loss or logit soft-capping, deterministic `bf16` baseline vs. `fp8` parity checks. |
| **5** | **Stopping at a Base Model (No Post-Training)** | The tokenizer already reserves `<|im_start|>` and `<|im_end|>` ([phase0_data.yaml](../../configs/phase0_data.yaml#L9-L10)), yet the roadmap ended at pretraining. | Add **Phase 4 — Post-Training (SFT & Alignment)**: curated Latvian + English instruction/chat SFT, `EN↔LV` translation & bilingual reasoning SFT, and DPO/preference alignment (plus optional verifiable math/code RL) to turn the best base checkpoint into a usable Latvian assistant. |

---

## 5. Why This Will Work & Expected Outcomes

### Why the Combined Method Works
1. **Tokenization Multiplier (`1.79×`):** EXP-000 already proved a `32k` Latvian-first tokenizer compresses Latvian at `1.90` vs. `3.40` tokens/word (`4.13` vs. `2.31` bytes/token) compared to `Qwen2.5-0.5B`. At the same sequence length and FLOP budget, Runa sees ~79% more Latvian semantic content and incurs roughly `~3.2×` fewer quadratic attention FLOPs on the same Latvian text.
2. **Data Quality > Raw Web Volume:** Cross-source deduplication, GPU quality filtering, synthetic Latvian educational/reasoning amplification, and capped-epoch WSD cooldown directly fix the low-resource ceiling that bottlenecks naive Latvian web training.
3. **Capacity-Compute Decoupling:** Engram gives a 300M–1B active model vastly larger static Latvian/world memory at $O(1)$ lookup cost (and can even be prefetched from host RAM during edge inference because lookups depend deterministically on token IDs). If `Looped` clears the MFU bar in `v2a`, the model also gains extra reasoning depth without parameter bloat.
4. **Modern Optimization + Overtraining:** `Muon + AdamW (zero-WD Engram)` paired with WSD overtraining (`50B–150B+` tokens) extracts far more capability per active parameter than Chinchilla-minimum cosine runs, and WSD lets us test multiple cooldown recipes cheaply.

### Realistic Expectations & Ceilings
* **What we will achieve:**
  * A compact **300M–1B active** Latvian-native model (+ Engram tables) that runs fast locally and can realistically **match or outperform 1.5B–3B general multilingual base/instruct models** on Latvian grammatical fluency, diacritic accuracy, local/cultural knowledge, and `EN↔LV` translation at a fraction of active inference FLOPs.
  * A clean, reproducible, open-source iso-FLOP ablation study showing exactly how **Engram (with diacritic-preserving hashing), Looped Depth, DiffAttn v2, MLA, Muon, and WSD** interact on a morphologically rich European language.
* **Honest boundaries:**
  * Even with synthetic amplification and overtraining, a 300M–1B active model will remain bounded relative to 30B–70B+ frontier models on obscure long-tail world trivia and deep multi-file software engineering. The design maximizes **Latvian capability per active FLOP** and **scientific clarity**, not frontier scale.
