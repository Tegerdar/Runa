# EXP-003 (Part 1): Phase 0B Cluster E2E Verification & Synthetic Latvian Generator Bake-Off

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

## 2. `EXP-003` (Part 1): Synthetic Latvian Bake-Off & `1× L40S FP8` Throughput Benchmark

All GPU runs served inside Singularity (`vllm/vllm-openai:latest` `9.2 GB`, `vllm/vllm-openai:qwen4` `9.0 GB`) via [slurm/_vllm_launch.sh](../../slurm/_vllm_launch.sh) and [03b_exp003_bakeoff.sbatch](../../slurm/03b_exp003_bakeoff.sbatch) against the cleaned Latvian smoke pool:

| Model & Precision | Hardware (`TP`) | Recipe (`N`) | Conc | Pass Rate | Diacritic Ratio | Gen Time | Total `tok/s` | **`tok/s` per GPU** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` (`effort=low`) | `2× L40S` (`TP=2`) | `textbook` (`30`) | `16` | `80.0%` (`24/30`) | `0.0997` | `50.2s` | `795.4` | `397.7` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `textbook` (`30`) | `16` | **`100.0%`** (`30/30`) | `0.1001` | `42.1s` | `571.6` | `285.8` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `textbook` (`60`) | `16` | **`100.0%`** (`60/60`) | `0.0997` | `74.5s` | `646.2` | `323.1` |
| `google/gemma-4-26B-A4B-it` (`BF16`) | `2× L40S` (`TP=2`) | `qa` (`60`) | `16` | **`100.0%`** (`60/60`) | `0.1003` | `116.9s` | `688.3` | `344.2` |
| **`google/gemma-4-26B-A4B-it` (`FP8`)** | **`1× L40S` (`TP=1`)** | `textbook` (`60`) | `16` | **`98.3%`** (`59/60`) | **`0.1005`** | `83.6s` | `589.9` | **`589.9` (`1.83×`)** |
| `utter-project/EuroLLM-22B-Instruct-2512` (`BF16`) | `1× L40S` (`TP=1`) | `textbook` (`30`) | — | Failed (`1m36s`) | — | — | — | `~44 GB` BF16 exceeds `45 GiB` VRAM w/ KV |

### Derived Cluster Throughput Math (`1× L40S FP8` vs `2× L40S BF16`)

* **`gemma-4-26B-A4B-it` fits cleanly on a single 46 GB L40S under `--quantization fp8`**, avoiding PCIe `TP=2` all-reduce overhead and lifting per-GPU throughput from `323.1 tok/s/GPU` to **`589.9 tok/s/GPU` (`+82.6%`)** even at conservative `concurrency=16`.
* Across 3× `2× L40S` nodes (**6 independent `1× L40S FP8` replicas**), baseline throughput reaches **`~3,540 tok/s`** (**`~306M` synthetic Latvian tokens/day**), cutting Core H cost per billion generated tokens nearly in half relative to `TP=2 BF16` (before `concurrency=64–128` + `--enable-prefix-caching` tuning).

---

## 3. Qualitative Latvian Audit & Prompt / Pipeline Takeaways

Side-by-side manual review of identical prompts (`lv_synth_textbook` and `lv_synth_qa`):

1. **`Gemma 4 26B-A4B-it` > `Qwen4-35B-A3B-FP8` on Latvian naturalness & instruction following:**
   * **Gemma 4** genuinely synthesizes concepts into structured Latvian textbook prose, preserves proper Latvian quotation marks (`„...”`), avoids foreign-word leaks, and achieved `100%` (`90/90` BF16) + `98.3%` (`59/60` FP8; 1 `low_lv_diacritics`) pass rates.
   * **Qwen4 (`effort=low`)** frequently copy-pasted source press-release phrasing under Markdown headers, exhibited foreign calques/leakage (*`"Consultanti"`* instead of *Konsultanti*, Russian guillemets `«...»`, gender mismatch *"Tuvākās apskates objekti"*), and dropped `6/30` (`20%`) outputs as `content: null` because thinking tokens exhausted the `1536`-token budget before emitting final text.
   * **Gemma 4 FP8 vs BF16:** `1× L40S FP8` matched `BF16` Latvian fluency; rare inflection slips observed in Gemma 4 (*"pirmās kārtas būvdarbām"*) motivate testing `google/gemma-4-31B-it` as a dense quality ceiling in Part 2.
2. **Recipe & Stage-Order Validation:**
   * **`lv_synth_qa` (`60/60 ok`):** Strong analytical Q&A, though it starts with a boilerplate preamble (*"Balstoties uz sniegto tekstu, šeit ir..."*) — prompt v2 should explicitly forbid meta-introductions.
   * **Quality filter necessity proven:** A hotel-booking advertisement passed basic dedup/hygiene in the smoke test and was rewritten in `EXP-003`, confirming that **Stage 3 distilled quality scoring (`score >= 2.5`) must gate Stage 4 synthetic generation**.

---

## 4. HPC & Data-Engineering Lessons Learned

1. **Dataset & Decontamination Config Fixes:**
   * `HPLT/HPLT2.0_cleaned` uses `lvs_Latn` (not `lav_Latn`); `uonlp/CulturaX` and `openlanguagedata/flores_plus` require gated HF terms accepted + active token; `allenai/MADLAD-400` requires `data_files` globbing under newer `datasets`.
2. **`datatrove` Latvian MinHash Requirements:**
   * Requires `datatrove[processing]` + `spacy` for the Latvian word tokenizer, `LV_STOP_WORDS` passed explicitly to `GopherQualityFilter` (default English stop words drop Latvian docs), `MinhashDedupBuckets` task count divisible by `num_buckets=14`, `MinhashDedupCluster` at `tasks=1, workers=1`, and nested `metadata.lid_score` extraction downstream.
3. **PCIe L40S & Singularity Containerization:**
   * Single-node `TP=2` on PCIe L40S hangs at NCCL init unless `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, and `--disable-custom-all-reduce` are set.
   * Building `vllm/vllm-openai` `.sif` containers on CPU nodes (staging OCI blobs on `/scratch` with `--mem=32G`) and launching GPU servers with `singularity exec --nv --cleanenv` isolates vLLM from host OS `/usr/include` or `nvcc` gaps, keeps Triton/Inductor caches on NVMe `/scratch`, and unlocks Day-0 `Qwen4` support.
4. **vLLM Response Hygiene (`f679f19`):**
   * Fixed `str(None) -> "None"` bug on reasoning-exhausted `content: null` responses, added `finish_reason`/`truncated` tracking, and added `english_prose_ratio()` (ignoring fenced/inline code blocks) to measure English leakage on `lv_synth_stem_code`.

---

## 5. Next Queued Benchmarks (`EXP-003` Part 2 & `EXP-004`)

1. **`lv_synth_stem_code` Bake-Off (English `FineWeb-Edu` → Latvian STEM Reasoning):**
   * Compare `google/gemma-4-26B-A4B-it` (`1× L40S FP8`, `c=64`), `google/gemma-4-31B-it` (`2× L40S BF16`, `c=32`), and `Qwen/Qwen4-35B-A3B-FP8` (`2× L40S`, `effort=off`, `c=64`) on pass rate, truncation, `en_leak`, diacritic ratio, and `ok tok/s`.
2. **`1× L40S FP8` Concurrency Ceiling:** Sweep `c=64` and `c=128` with `--enable-prefix-caching` on `lv_synth_textbook`.
3. **`EXP-004` Stage 3 Quality Judge Calibration:** Grade `500` `lv_clean` docs (`0–5` rubric) to validate score spread, spot-check bucket boundaries (`<2.5` vs `2.5–4.0` vs `>=4.0`), and benchmark `mdeberta-v3-base` distillation before scoring the full `FineWeb-2 + HPLT2 + CulturaX` Latvian corpus.
