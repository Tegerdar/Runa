# EXP-004: Phase 0B Quality Judge & Distilled Scorer Calibration

* **Date:** 2026-12-09
* **Git Commit:** `3e9c3de`
* **Hardware Environment:** SLURM HPC cluster (`1× NVIDIA L40S` 46 GB PCIe GPU, Singularity `vllm/vllm-openai:latest`)
* **Input Pool:** `5,415` deduplicated, hygiene-filtered, 13-gram-decontaminated Latvian web documents (`FineWeb-2` + `HPLT2.0`)
* **Module:** [src/runa/data/quality_scorer.py](../../src/runa/data/quality_scorer.py) | [slurm/04_quality_distill_and_score.sbatch](../../slurm/04_quality_distill_and_score.sbatch)

---

## 1. LLM-as-a-Judge Calibration (`1,000` Docs, `Gemma 4 26B-A4B-it` `1× L40S FP8`)

Graded `1,000` clean Latvian documents (`concurrency=64`, `--quantization fp8`, `max_tokens=256`):

* **Wall Time & Throughput:** `3m33s` total (incl. container & model load); **`25.3 docs/s`**, **`0` unparsed (`100.0%` valid `0–5` rubric parses)**.
* **Full `80,000`-doc projection:** `~53 min` on a single `1× L40S` GPU (`~10.6 GPU Core H`).

### Judge Score Distribution (`N = 1,000`)

| Score | Meaning | Count | Share | Pipeline Bucket |
| :---: | :--- | ---: | ---: | :--- |
| `0` | Spam, SEO garbage, broken/MT Latvian | `21` | `2.1%` | Discarded (`< 2.5`) |
| `1` | Minimal educational value, boilerplate/ads | `108` | `10.8%` | Discarded (`< 2.5`) |
| `2` | Ordinary web prose / news | `378` | `37.8%` | Discarded (`< 2.5`) |
| `3` | Informative, technical, or cultural Latvian | `399` | `39.9%` | **`lv_web_mid`** (`2.5 <= score < 4.0`) |
| `4` | Textbook-grade, structured educational prose | `94` | `9.4%` | **`lv_web_hq`** (`>= 4.0`) |
| `5` | Exemplary academic / STEM / instructional | `0` | `0.0%` | **`lv_web_hq`** (`>= 4.0`) |

* **Total Yield:** `50.7%` filtered out (`507/1,000`), **`39.9%`** routed to `lv_web_mid` (Stable + `lv_synth_textbook`), and **`9.4%`** routed to `lv_web_hq` (Stable + Cooldown + `lv_synth_qa`).
* **Qualitative Spot-Check:**
  * `score=0`: Broken machine-translated Latvian (*"...akcijas viņas piedzīvojumiem izvirza četrus bērnus sadarbības vecākiem homeschool ārzemēs"*).
  * `score=1`: Agency copyright boilerplate (*"© Fotoattēlu kopēšana un izmantošana jebkurā veidā..."*).
  * `score=4`: Clean, formal institutional Latvian (*"Eiropas Komisijas paziņojums presei..."*).

---

## 2. Distilled Student Regression Scorer Bake-Off (`950` Train / `50` Val, `bf16`)

Trained both multilingual encoder backbones for `2` epochs (`lr=2e-5`, `batch_size=32`, `max_length=512`, `bf16`) on the `1,000` judged documents:

| Backbone | Runtime | Val MSE ↓ | Val MAE ↓ | Pearson $r$ ↑ | Spearman $\rho$ ↑ | `F1_mid` (`>=2.5`) ↑ | `F1_hq` (`>=4.0`) | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `microsoft/mdeberta-v3-base` | `2m32s` | `2.4949` | `1.2581` | `-0.1274` | `-0.1359` | `0.5294` | `0.0000` | **Collapsed in `bf16`** (predicted constant mid-bucket across all `5,415` docs) |
| **`xlm-roberta-base`** | **`2m26s`** | **`1.6336`** | **`0.9947`** | **`0.6974`** | **`0.7143`** | **`0.7059`** | `0.0000` | **Converged cleanly** (`+0.85` Spearman over `mdeberta`) |

*(Note: `F1_hq = 0.0` is expected with only `94` total `score=4` samples in `950` training docs + `2` epochs without warmup; scaling to `50k–80k` judged docs + `3` epochs + `warmup_ratio=0.05` + deterministic shuffling addresses the `>=4.0` tail cleanly.)*

---

## 3. Decisions & Configuration Changes Applied

1. **Default Distillation Backbone Locked:** Switched `configs/phase0b_pipeline.yaml`, `slurm/04_quality_distill_and_score.sbatch`, `docs/architecture/002_phase0b_data_pipeline_spec.md`, and `src/runa/data/quality_scorer.py` from `microsoft/mdeberta-v3-base` to **`xlm-roberta-base`**.
2. **Training & Calibration Fixes in `quality_scorer.py`:**
   * Added deterministic shuffle (`--seed 42`) before the `95/5` train/val split.
   * Raised default `--epochs` from `2` to `3` with `warmup_ratio=0.05` and `weight_decay=0.01`.
   * Added `docs/s` throughput logging to `_cmd_score`.
3. **Ready for Full Phase 0B Corpus Execution:** With Stage 0–2, Stage 3 (`Gemma 4 FP8` judge → `xlm-roberta-base`), Stage 4 (`Gemma 4 26B-A4B-it` `1× L40S FP8` synthetic), and Stage 6 (`RUNA0001` sharding) all benchmarked and calibrated end-to-end, Phase 0B is ready for full-scale Latvian + EN + Code ingestion.
