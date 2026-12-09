# ADR-002: Phase 0B Flagship Data Pipeline Specification (`50B–150B+` Tokens)

* **Date:** 2026-12-08
* **Status:** Accepted
* **Related:** [ADR-001](001_training_plan_and_ablation_redesign.md) | [EXP-001](../experiments/001_phase0_tokenizer_mix_vocab_ablation.md) | [EXP-002](../experiments/002_phase0_runa49k_production_tokenizer.md)
* **Target Infrastructure:** SLURM HPC cluster with `2× L40S` GPUs per node (48 GB each, native `bf16` + `fp8`), BeeGFS shared filesystem, and local NVMe scratch.

---

## 1. Scope & Rollout Strategy

Rather than building a toy Phase 0 dataset first, Phase 0B engineers the **flagship `50B–150B+` token corpus** upfront so both Phase 2 ablations (`3B–10B` slices) and the Phase 3 flagship run (`50B–150B+` tokens) sample cleanly from the exact same deduplicated, quality-scored, decontaminated per-domain shard pools.

* **Frozen Tokenizer:** `data/tokenizer/runa_49k.json` (`49,152` vocab, `200 MB` byte-weighted `70/20/10`, `uint16`-compatible, `EXP-002`).

---

## 2. Raw Data Sources (Open HF + Free-to-Accept Gated via `HF_TOKEN`)

| Bucket | Target Share | Sources | Role |
| :--- | :--- | :--- | :--- |
| **Latvian Web** | Core LV base | `HuggingFaceFW/fineweb-2` (`lvs_Latn`), `HPLT/HPLT2.0_cleaned` (`lvs_Latn`), `uonlp/CulturaX` (`lv`), `allenai/MADLAD-400` (`lv`) | Combined prior to global MinHash-LSH dedup |
| **Latvian Curated** | Cooldown-capped | `wikimedia/wikipedia` (`20231101.lv`), OPUS `EN↔LV` parallel corpora | Reserved for WSD Cooldown, capped at `≤3.0` epochs |
| **Latvian Synthetic** | `10B–30B+` tokens | Grounded rewrites/reasoning/Q&A from LV web, EN-Edu, and Python code | Breaks the raw Latvian web token ceiling |
| **English** | `20%` overall | `HuggingFaceFW/fineweb-edu` (`sample-100BT`), `mlfoundations/dclm-baseline-1.0` | Cross-lingual reasoning & world knowledge |
| **Code** | `10%` overall | `HuggingFaceTB/stack-edu` / `bigcode/starcoderdata` (Python-heavy) | Algorithmic structure & coding transfer |

---

## 3. Pipeline Architecture (Hybrid Orchestration)

We split responsibilities cleanly between **`datatrove`** (heavy distributed SLURM dedup) and **`src/runa/data/`** (Runa-specific Latvian logic, GPU scoring, synthetic generation, and binary sharding):

1. **Stage 1 — Global Exact & MinHash-LSH Deduplication ([dedup_datatrove.py](../../src/runa/data/dedup_datatrove.py)):**
   * Runs `datatrove` URL/exact-hash dedup + 4-stage MinHash-LSH (`112` hashes = `14` bands × `8` rows, `5`-grams) across **all Latvian web sources pooled together** + standard Gopher/C4/FineWeb boilerplate heuristics, outputting Zstd Parquet to BeeGFS.
2. **Stage 2 — Latvian Hygiene & 13-Gram Decontamination ([hygiene.py](../../src/runa/data/hygiene.py), [decontaminate.py](../../src/runa/data/decontaminate.py)):**
   * **Latvian Diacritic & Repetition Hygiene:** Enforces `min_lv_diacritic_ratio >= 0.025` (dropping broken ASCII-stripped Latvian like *"maja pie ezera"*), alpha ratio `>= 0.60`, duplicate-line ratio `<= 0.30`, top-5-gram repetition `<= 0.15`, and fastText LID score `>= 0.65`.
   * **Benchmark Decontamination:** Computes 13-word `blake2b` shingle hashes after `NFC` + lowercase normalization **with Latvian diacritics strictly preserved** (`māja` $\neq$ `maja`), stripping any training document matching `Belebele (lvs_Latn)`, `FLORES (EN↔LV)`, `Global-MMLU`, or held-out validation splits.
3. **Stage 3 — Distilled Quality Classifier ([quality_scorer.py](../../src/runa/data/quality_scorer.py)):**
   * Follows the `FineWeb-Edu` distillation recipe:
     1. `judge`: Score `50k–100k` deduplicated Latvian documents on a `0–5` rubric via vLLM on `1× L40S` (`FP8`).
     2. `train`: Fine-tune `xlm-roberta-base` as a regression scorer (`microsoft/mdeberta-v3-base` collapsed in `bf16` during `EXP-004`).
     3. `score`: Infer scores over the full Latvian pool in `bf16`, partitioning into **`lv_web_mid`** (`2.5 <= score < 4.0`, Stable) and **`lv_web_hq`** (`score >= 4.0`, Stable + Cooldown). Documents `< 2.5` are discarded.
4. **Stage 4 — Synthetic Latvian Bake-Off (`EXP-003`) & Amplification ([synthetic_lv.py](../../src/runa/data/synthetic_lv.py)):**
   * **Generator Bake-Off (`EXP-003`):** Compare **`Qwen/Qwen4-35B-A3B-FP8`** (Apache 2.0, `3.8B` active MoE, adjustable `reasoning_effort` = `"off"`/`"low"`/`"high"`/`"xhigh"`, `TP=2` on `2× L40S`), **`google/gemma-4-26B-A4B-it`** (Apache 2.0, `~4B` active MoE, `TP=2`), and **`utter-project/EuroLLM-22B-Instruct-2512`** (Apache 2.0 EU/Latvian specialist, `2× 1-GPU` replicas per node) on identical grounded prompts, measuring Latvian grammar naturalness, diacritic integrity, and tokens/sec.
   * **Grounded 3-Recipe Generation:**
     * `lv_synth_textbook`: Rewrite real Latvian web articles into clear, textbook-grade Latvian explanations.
     * `lv_synth_stem_code`: Transform English `FineWeb-Edu` and Python snippets into step-by-step Latvian reasoning traces and code explanations.
     * `lv_synth_qa`: Synthesize multi-turn/structured Q&A and comprehension exercises grounded in Latvian source passages.
   * Every generated output is gated by `verify_synthetic_lv_output` (refusal filter + Latvian diacritic/repetition hygiene).

---

## 4. Per-Domain `RUNA0001` Shards, Framing & WSD Mixing

* **Document Boundary Framing ([shards.py](../../src/runa/data/shards.py), [build_domain_shards.py](../../src/runa/data/build_domain_shards.py)):**
  * Every document is packed as **`[<|bos|>, doc_tokens..., <|eos|>]`** (`bos_id = 0`, `eos_id = 1` in `runa_49k.json`), giving an explicit start token for attention sinks and clean delimiter semantics for Engram $N$-gram boundary resets and intra-document causal attention masking.
* **Per-Domain Shard Pools (`BeeGFS`-tuned):**
  * Each domain is tokenized once into sequential `RUNA0001` `uint16` shards of `250M` tokens (`~500 MB`/shard) under `<shards_root>/<domain>/train_XXXXX.bin`, plus deterministic BLAKE2b held-out validation shards under `<shards_root>/val/<domain>/` and dedicated `>= 8,192`-token long-context validation shards under `<shards_root>/val/<domain>_long8k/`.
* **Runtime WSD Mixer (`MultiDomainShardLoader`):**
  * Samples deterministically across domain pools via deficit-by-weight queuing from declarative schedules ([stable_70_20_10.yaml](../../configs/schedules/stable_70_20_10.yaml) and [cooldown_hq.yaml](../../configs/schedules/cooldown_hq.yaml)).
  * Enforces hard per-domain `max_epochs` caps (capping `lv_wiki` and `lv_opus` at `<= 3.0` epochs in Cooldown) and exposes `state_dict()` / `load_state_dict()` for exact SLURM `SIGUSR1` preemption resume.

---

## 5. Native FP8 Training Contract (Downstream Phase 1/2 Hook)

On `2× L40S` (Ada `sm_89` native FP8 Tensor Cores), Phase 1/2 will support an explicit `fp8: bool` training flag via `torchao.float8` + `torch.compile`:
* **In FP8 (`e4m3fn`/`e5m2`):** Large 2D hidden linear GEMMs (QKV/O projections, SwiGLU MLPs).
* **Strictly kept in `bf16`/`fp32`:** Master weights, Muon/AdamW optimizer states, input token embeddings, LM head, `RMSNorm` / `QK-Norm`, attention softmax, residual stream, and sparse **Engram** lookup tables.
* **Verification gate:** Run a controlled `bf16` vs `fp8` parity benchmark (`BPB` delta + `tokens/sec` MFU gain) on `2× L40S` before enabling FP8 for the `50B–150B+` flagship run.
