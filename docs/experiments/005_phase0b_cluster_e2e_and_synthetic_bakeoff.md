# EXP-003: Phase 0B Cluster E2E Verification & Synthetic Latvian Generator Bake-Off (Complete)

* **Date:** 2026-12-08 – 2026-12-09
* **Git Commits:** `4082cc1..f679f19`
* **Hardware Environment:** SLURM HPC cluster (`cpu` nodes with 515 GB RAM + 12 TB local NVMe `/scratch`; 3× `gpu` nodes with `2× NVIDIA L40S` 46 GB PCIe GPUs each; shared BeeGFS storage; Singularity `3.11.4`)
* **Software Stack:** Python `3.12` (`.venv`), `datatrove[processing]`, `vllm/vllm-openai:latest` & `vllm/vllm-openai:qwen4` Singularity `.sif` containers
* **Config / Tokenizer:** [configs/phase0b_pipeline.yaml](../../configs/phase0b_pipeline.yaml) | Frozen `data/tokenizer/runa_49k.json` (`EXP-002`)

---

## 1. CPU Pipeline End-to-End Smoke Verification (`Stage 0 → 1 → 2 → 6`, `10,000` Raw LV Docs)

Submitted through [slurm/submit.sh](../../slurm/submit.sh) to verify the full Phase 0B curation and sharding pipeline end-to-end before scaling to `50B–150B+` tokens:

| Stage | Script / Module | Elapsed | Input → Output | Key Yield & Stats |
| :--- | :--- | ---: | :--- | :--- |
| **Stage 0** | [00_stage_sources.sbatch](../../slurm/00_stage_sources.sbatch) (`stage_sources.py`) | `4m10s` | HF Streaming → Zstd Parquet | `5,000` `FineWeb-2` (`lvs_Latn`, `7.28 MB`) + `5,000` `HPLT2.0_cleaned` (`lvs_Latn`, `19.62 MB`) = `10,000` docs (`26.90 MB`) |
| **Stage 1** | [01_dedup_lv.sbatch](../../slurm/01_dedup_lv.sbatch) (`dedup_datatrove.py`) | `5m21s` | `10,000` → `5,852` docs | 4-stage `datatrove` MinHash-LSH (`14×8`, `5`-grams) + Latvian Gopher (`LV_STOP_WORDS`) → `18 MB` Parquet (`-41.5%` cross-source dupes/boilerplate) |
| **Stage 2a** | [02_hygiene_decontam.sbatch](../../slurm/02_hygiene_decontam.sbatch) (`hygiene.py`, 2-way array) | `13–14s` | `5,852` → `5,714` docs | `97.6%` kept; dropped `54` `low_lv_diacritics`, `15` `low_lid` (via nested `metadata.lid_score`), `69` `too_long` |
| **Stage 2b** | [02_hygiene_decontam.sbatch](../../slurm/02_hygiene_decontam.sbatch) (`decontaminate.py`) | *(incl. above)* | `5,714` → **`5,415`** docs | Indexed **`276,713`** 13-gram hashes (`203,687` val holdout + `55,372` `Belebele` + `17,654` `FLORES+`); dropped `299` contaminated docs |
| **Stage 6** | [06_build_domain_shards.sbatch](../../slurm/06_build_domain_shards.sbatch) (`build_domain_shards.py`) | `12s` | `5,415` docs → `RUNA0001` | **`3,674,862` train tokens** + `4,797` val tokens (`~680 tok/doc` avg, `uint16` with `<|bos|>`/`<|eos|>`, staged on `/scratch` → BeeGFS) |

---

## 2. `EXP-003` Synthetic Latvian Bake-Off (`Part 1` & `Part 2` Complete)

All GPU runs served inside Singularity (`vllm/vllm-openai:latest` `9.2 GB`, `vllm/vllm-openai:qwen4` `9.0 GB`) via [slurm/_vllm_launch.sh](../../slurm/_vllm_launch.sh) and [03b_exp003_bakeoff.sbatch](../../slurm/03b_exp003_bakeoff.sbatch):

### Part 1: Initial Model Comparison & `1× L40S FP8` Discovery (`30–60` Docs)

| Model & Precision | Hardware (`TP`) | Recipe (`N`) | Conc | Pass Rate | Diacritic Ratio | Gen Time | Total `tok/s` | **`tok/s` per GPU** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` (`effort=low`) | `2× L40S` (`TP=2`) | `textbook` (`30`) | `16` | `80.0%` (`24/30`) | `0.0997` | `50.2s` | `795.4` | `397.7` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `textbook` (`30`) | `16` | **`100.0%`** (`30/30`) | `0.1001` | `42.1s` | `571.6` | `285.8` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `textbook` (`60`) | `16` | **`100.0%`** (`60/60`) | `0.0997` | `74.5s` | `646.2` | `323.1` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `qa` (`60`) | `16` | **`100.0%`** (`60/60`) | `0.1003` | `116.9s` | `688.3` | `344.2` |
| **`google/gemma-4-26B-A4B-it` (`FP8`)** | **`1× L40S` (`TP=1`)** | `textbook` (`60`) | `16` | **`98.3%`** (`59/60`) | **`0.1005`** | `83.6s` | `589.9` | **`589.9` (`1.83×`)** |
| `utter-project/EuroLLM-22B-Instruct-2512` (`BF16`) | `1× L40S` (`TP=1`) | `textbook` (`30`) | — | Failed (`1m36s`) | — | — | — | `~44 GB` BF16 exceeds `45 GiB` VRAM w/ KV |

### Part 2: `lv_synth_stem_code` (`en_edu`), Dense `31B` Ceiling & `c=128` Sweep (`60` Docs)

| Model & Precision | Hardware (`TP`) | Recipe (`N`) | Conc | Pass Rate | Trunc (`1536`) | Diacritic | `en_leak` | Gen Time | **`ok tok/s` / GPU** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`google/gemma-4-26B-A4B-it` (`FP8`)** | **`1× L40S` (`TP=1`)** | `textbook` (`60`) | `128` | **`100.0%`** (`60/60`) | **`0.0%`** | `0.0989` | **`0.0001`** | `51.3s` | **`930.6`** |
| **`google/gemma-4-26B-A4B-it` (`FP8`)** | **`1× L40S` (`TP=1`)** | `stem_code` (`60`) | `64` | **`98.3%`** (`59/60`) | `15.0%` | `0.0914` | **`0.0043`** | `82.8s` | **`924.3`** (`942.8` raw) |
| `google/gemma-4-31B-it` (`BF16` dense) | `2× L40S` (`TP=2`) | `stem_code` (`60`) | `32` | **`100.0%`** (`60/60`) | `6.7%` | `0.0939` | `0.0016` | `364.5s` | `101.8` (`203.6` total) |
| `Qwen/Qwen4-35B-A3B-FP8` (`effort=off`) | `2× L40S` (`TP=2`) | `stem_code` (`60`) | `64` | `HTTP 400` | — | — | — | — | vLLM OpenAI schema rejects `"off"` (expects `"none"`) |

### Decision & Derived Cluster Throughput Math

* **Winner Locked: `google/gemma-4-26B-A4B-it` on `1× L40S` with `--quantization fp8` (`TP=1`, `c=64–128`).**
* **Efficiency gain:** **`930.6 ok tok/s/GPU`** at `c=128` (`100%` pass, `0.0%` truncation, `0.0001` English leakage) — **`9.1×` faster per GPU-hour** than dense `google/gemma-4-31B-it` (`101.8 tok/s/GPU`) and **`2.9×` faster per GPU-hour** than `2× L40S BF16 TP=2 c=16` (`323.1 tok/s/GPU`).
* **Cluster scale projection (6× `1-GPU FP8` replicas across 3× `2× L40S` nodes):** **`~5,580 ok tok/s`** = **`~482M` verified synthetic Latvian tokens/day** (`~3B` tokens in `~6.2` days, `~10B` tokens in `~21` days).

---

## 3. Qualitative Latvian Audit & Prompt / Pipeline Refinements Applied

Side-by-side manual review of identical prompts (`lv_synth_textbook`, `lv_synth_qa`, `lv_synth_stem_code`):

1. **`Gemma 4 26B-A4B-it` vs `Qwen4-35B-A3B-FP8`:**
   * **Gemma 4** synthesizes concepts into coherent Latvian textbook prose, preserves proper Latvian quotation marks (`„...”`), avoids foreign-word leaks, and converts English STEM/humanities `FineWeb-Edu` documents into clean Latvian (`en_leak = 0.0043`).
   * **Qwen4 (`effort=low`)** frequently copy-pasted source phrasing under Markdown headers, exhibited foreign calques/leakage (*`"Consultanti"`*, Russian guillemets `«...»`, gender mismatch *"Tuvākās apskates objekti"*), and dropped `6/30` (`20%`) outputs as `content: null` when reasoning tokens hit `1536`.
   * **`26B-A4B` vs `31B` dense:** Both models still exhibit rare minor Latvian typos (*"vēstrmu"*, *"Dzeinas"* even in `31B`), so `31B` does **not** justify a `9.1×` throughput penalty.
2. **Prompt & Pipeline Polish Applied After `EXP-003`:**
   * **Forbid assistant meta-preambles:** Both `26B-A4B` and `31B` opened `stem_code`/`qa` outputs with *"Šeit ir detalizēts skaidrojums..."* / *"Balstoties uz sniegto tekstu..."*. Updated all 3 `RECIPE_PROMPTS` to forbid intro chatter and added `strip_assistant_preamble()` in [synthetic_lv.py](../../src/runa/data/synthetic_lv.py).
   * **Broaden `lv_synth_stem_code` prompt:** Updated *"STEM vai koda avotu"* → *"izglītojošo, STEM vai koda avotu"* so humanities essays in `FineWeb-Edu` are framed naturally without meta-disclaimers.
   * **Eliminate `stem_code` truncation (`15%` at `1536`):** Raised default `MAX_TOKENS=2048` in [05_synthetic_lv_array.sbatch](../../slurm/05_synthetic_lv_array.sbatch).
   * **Quality filter necessity proven:** A hotel-booking advertisement passed basic dedup/hygiene in the smoke pool and was rewritten in `EXP-003`, confirming **Stage 3 (`score >= 2.5`) must gate Stage 4 synthetic generation**.

---

## 4. HPC & Data-Engineering Lessons Learned

1. **Dataset & Decontamination Config Fixes:** `HPLT/HPLT2.0_cleaned` uses `lvs_Latn` (not `lav_Latn`); `uonlp/CulturaX` and `openlanguagedata/flores_plus` require gated HF access; `allenai/MADLAD-400` requires `data_files` globbing under newer `datasets`.
2. **`datatrove` Latvian MinHash Requirements:** Requires `datatrove[processing]` + `spacy`, `LV_STOP_WORDS` passed explicitly to `GopherQualityFilter`, `MinhashDedupBuckets` task count divisible by `num_buckets=14`, `MinhashDedupCluster` at `tasks=1, workers=1`, and nested `metadata.lid_score` extraction downstream.
3. **PCIe L40S & Singularity Containerization:** Single-node `TP=2` on PCIe L40S requires `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, and `--disable-custom-all-reduce`. Running `vllm serve` inside Singularity (`--nv --cleanenv`, `/scratch` caches, `--enable-prefix-caching`) eliminates host OS `/usr/include`/`nvcc` issues and unlocks Day-0 models, while `1× L40S FP8` (`TP=1`) removes PCIe communication overhead altogether.

---

## 5. Next Step: `EXP-004` Quality Judge Calibration & Full Corpus Launch

1. **`EXP-004` Stage 3 Smoke Calibration (`1× L40S FP8`):** Grade `500` `lv_clean` docs with `Gemma 4 26B-A4B-it` (`0–5` rubric) to inspect score distribution and spot-check bucket boundaries (`<2.5` vs `2.5–4.0` vs `>=4.0`), then train & benchmark `mdeberta-v3-base` validation MSE / Spearman $\rho$ / F1.
2. **Full Phase 0B Corpus Execution:** Stage full `FineWeb-2 + HPLT2 + CulturaX` (`--overwrite`), run `datatrove` MinHash-LSH + hygiene + decontamination, distill & score the full Latvian pool, run 6-replica `1× L40S FP8` synthetic generation, and shard per-domain `RUNA0001` pools.
