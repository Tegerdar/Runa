# ADR-004: Critical Audit of Phase 0B, Weakest Points, and Problem 1 Scaling Remediation

* **Date:** 2026-12-09
* **Status:** Proposed / Benchmark Gate Active (`EXP-005`)
* **Related:** [ADR-001](001_training_plan_and_ablation_redesign.md) | [ADR-002](002_phase0b_data_pipeline_spec.md) | [ADR-003](003_tokenizer_frontier_research_and_upgrade_plan.md) | [EXP-002c](../experiments/004_phase0_tokenizer_indent_cap_ablation.md) | [EXP-003](../experiments/005_phase0b_cluster_e2e_and_synthetic_bakeoff.md) | [EXP-004](../experiments/006_phase0b_quality_judge_and_scorer_calibration.md) | [EXP-005](../experiments/007_exp005_problem1_scaling_benchmark.md)

---

## Executive Summary

Although Runa's Phase 0/0B engineering discipline (reproducible experiment logs, ADRs, unit tests, Singularity/SLURM automation) is strong, a critical audit reveals **three structural weak points** that block declaring Phase 0B *"production ready"* for full-scale sharding and pretraining. Each weak point is documented below in three parts: **(1) Clearly Stated Problem**, **(2) Proposed Solutions**, and **(3) Why This Works & Why the Recommended Solution Is Best**, accounting for the cluster administrator's real hardware trajectory (`3 × 2× L40S` PCIe nodes today, scaling to additional `4× L40S` PCIe nodes).

---

## Weak Point 1: Corpus Epoch Blowup & Multi-Node PCIe/Ethernet Scaling Mismatch

### 1. Clearly Stated Problem

Two coupled scaling limits collide directly with the current `50B–150B+` flagship plan ([ROADMAP.md](../../ROADMAP.md#L15-L19), [ADR-001](001_training_plan_and_ablation_redesign.md#L6-L93), [stable_70_20_10.yaml](../../configs/schedules/stable_70_20_10.yaml)):

1. **Data-Supply Ceiling (Uncapped Latvian Epoch Blowup):**
   * Official metadata puts `FineWeb-2` (`lvs_Latn`) at `33.36 GB` (~`5.37B` multilingual tokens; ~`6.7B` Runa tokens raw) and `HPLT 2.0` (`lvs-Latn` cleaned) at `27.43 GB` (~`5.5B` Runa tokens raw).
   * After `-41.5%` cross-source MinHash/Gopher deduplication (`EXP-003`), `-7.5%` hygiene/decontamination (`EXP-003`), and `-50.7%` quality filtering (`EXP-004`), the combined deduplicated Latvian web (`FineWeb-2 + HPLT2 + CulturaX + MADLAD-400`) yields roughly `~3B–4B` tokens of `lv_web_mid` (`39.9%`) and only **`~550M–750M` tokens of `lv_web_hq` (`9.4%`)**.
   * While [cooldown_hq.yaml](../../configs/schedules/cooldown_hq.yaml#L8-L15) caps `lv_wiki` and `lv_opus` at `max_epochs: 3.0`, [stable_70_20_10.yaml](../../configs/schedules/stable_70_20_10.yaml#L4-L19) leaves `lv_web_mid` (`25%`), `lv_web_hq` (`15%`), and `lv_synth_*` (`30%`) **completely uncapped** (as is `lv_web_hq` at `25%` in Cooldown). Drawing `15%` uncapped `lv_web_hq` over a `100B` Stable run (`15B` tokens) repeats those same documents **`20–27+` epochs**—far beyond the **~4-epoch saturation threshold** (`R_D* = 15.387`) proved in Muennighoff et al. (*Scaling Data-Constrained Language Models*, NeurIPS 2023 / JMLR).
2. **Compute & Interconnect Ceiling (Heterogeneous PCIe L40S Nodes):**
   * `ADR-001` and `ROADMAP.md` assume *"effectively unlimited GPU hours (L40S / A100 / H200)"*. In reality, the cluster consists of **`3 × 2× L40S` (46 GB PCIe Gen4 x16, no NVLink, no InfiniBand)** running with `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` ([_vllm_launch.sh](../../slurm/_vllm_launch.sh#L50-L51)), with `24h` max walltime and `Core H` billing (`1 GPU-hr = 12 Core H`).
   * Adding **`4× L40S` PCIe nodes** boosts total FP8 compute (`733 TFLOP/s` dense FP8/GPU) and embarrassingly parallel `1× L40S FP8` synthetic generation (`~1.29B tok/day` across 16 GPUs at `EXP-003`'s `930.6 ok tok/s/GPU`), **but** standard multi-node synchronous FSDP2 across heterogeneous `2× L40S` + `4× L40S` nodes over commodity Ethernet will stall on per-step `all_gather`/`reduce_scatter` collectives.

### 2. Proposed Solutions

* **Solution 1A (Recommended): Cap Real-Data Epochs (`<= 4.0`), Add `CLARIN-LV`/`LNCC` & Score-2 Retention, and Train via Intra-Node DDP/HSDP (`torchao` FP8) + Inter-Node DiLoCo / Streaming DiLoCo**
  * Enforce `max_epochs <= 4.0` on **every** real Latvian domain (`lv_web_hq`, `lv_web_mid`, `lv_wiki`, `lv_opus`) in both Stable and Cooldown schedules.
  * Expand unique real Latvian supply by ingesting **CLARIN-LV / LNCC** (`~2.6B` native tokens, including the balanced `123M`-token **LVK2022** corpus) and retaining/rephrasing clean score-2 web prose (`37.8%` of `EXP-004`), shifting Stable to `~55% LV / 30% EN / 15% Code` (returning to `~70% LV` in Cooldown).
  * Keep tight collective communication **strictly inside each node** (`DDP` or intra-node `HSDP` with `torchao` FP8 + `enable_fsdp_float8_all_gather=True` + `torch.compile`, since a `300M–1B` active model fits effortlessly inside `48 GB`/GPU), and synchronize across nodes via **DiLoCo / Streaming DiLoCo** (node-leader outer Nesterov momentum every $H = 30\text{–}100$ inner steps or asynchronous fragment streaming).
  * As cluster admin, utilize **100% of heterogeneous nodes** (`4× L40S` + `2× L40S` nodes in elastic DiLoCo, or `4× L40S` for training while `2× L40S` backfills `1-GPU FP8` synthetic generation) and stage shards onto local NVMe `/scratch`.
* **Solution 1B: Homogeneous `4× L40S` Synchronous HSDP + Heavy Gradient Accumulation + Shrink Target to `25B–40B` Tokens**
  * Exclude `2× L40S` nodes from multi-node training so all training nodes are homogeneous `4× L40S`, use `2D` HSDP with `torchao` FP8 + large gradient accumulation (`4–8M` token global batches) to amortize Ethernet latency, and shrink the flagship run to `25B–40B` tokens (`<= 10%` synthetic) so `lv_web` stays near `<= 4` epochs.
* **Solution 1C: Cluster-Admin Fabric Audit & Tuning (PCIe ACS/P2P + RoCEv2/NCCL)**
  * As cluster admin, audit BIOS/IOMMU/PCIe ACS (`Access Control Services`) on `2× L40S` and `4× L40S` nodes to re-enable intra-node `NCCL_P2P` (`NCCL_P2P_DISABLE=0`), verify RDMA/RoCEv2 (`PFC`/`ECN`, `NCCL_IB_DISABLE=0`, `NCCL_BUFFSIZE=4194304`), and run A/B NCCL collective sweeps before selecting the parallelization topology.

### 3. Why This Works & Why **Solution 1A (+ Admin PCIe/ACS Audit from 1C)** Is Best

* **Why it works:**
  * **Muennighoff et al. (2023 / JMLR)** demonstrated across 400+ runs that up to `~4` epochs of unique data yields near-unique-data scaling, whereas `20–27+` epochs wastes >80% of drawn tokens (`D_eff` asymptotes at `U * (1 + 15.387)`). Adding `CLARIN-LV/LNCC` (`2.6B` tokens) + score-2 retention + `max_epochs <= 4.0` eliminates silent memorization.
  * **DiLoCo Scaling Laws (2025)** and **Streaming DiLoCo (2025–2026)** establish that inner local steps + outer Nesterov momentum (or sequential fragment streaming) match or outperform synchronous data-parallel scaling at `1B+` scale while reducing inter-node network bandwidth by **`65×–100×`** and tolerating larger global batches.
  * `torchao` FP8 + `torch.compile` utilizes L40S's `733 TFLOP/s` dense FP8 Tensor Cores (`1.2×–1.5×` speedup over `BF16` at 1B scale) while keeping memory comfortably below `48 GB`/GPU.
* **Why 1A (+ 1C PCIe/ACS audit) is best:**
  * **1B** leaves existing `3 × 2× L40S` nodes unused during training and relies on oversized global batches that can degrade small-model sample efficiency.
  * **1C alone** improves hardware fabric bandwidth (`MFU`), **but does zero to fix the Latvian data epoch blowup**.
  * **1A** solves *both* axes simultaneously and natively exploits heterogeneous `2× L40S` + `4× L40S` nodes—and pairing it with **1C's admin PCIe/ACS check** gives free intra-node P2P speedups inside every node's DiLoCo island.

### 4. Problem 1 Benchmark Gate (`EXP-005`)

All proposed solutions for Problem 1 are benchmarked head-to-head in [EXP-005](../experiments/007_exp005_problem1_scaling_benchmark.md):
* **`EXP-005a` (`src/runa/bench/bench_problem1_data.py`):** Exact Muennighoff effective-token, domain-epoch, and `6 / 14 / 22 L40S` fleet wall-clock / Core-H comparison across Baseline, `1A`, `1B`, and `1C`.
* **`EXP-005b` (`src/runa/bench/bench_problem1_gpu.py` + `slurm/07*.sbatch`):** Multi-node `300M` & `1B` L40S throughput/MFU/comm-overhead benchmark (`fsdp2_bf16`, `hsdp_gradaccum_fp8`, `diloco_ddp_fp8`, `streaming_diloco_ddp_fp8`) and admin `fabric_audit` A/B sweep (`P2P=0/1`, `IB=0/1`).

---

## Weak Point 2: Miscalibrated Quality Scorer (`EXP-004`) & Fragile, Single-Teacher Synthetic Pipeline (`EXP-003`)

### 1. Clearly Stated Problem

1. **Scorer calibration is broken (`EXP-004`):** In [006_phase0b_quality_judge_and_scorer_calibration.md](006_phase0b_quality_judge_and_scorer_calibration.md#L18-L45), the `Gemma 4` judge assigned **`0 / 1,000`** documents a score of `5` (distribution `{0:21, 1:108, 2:378, 3:399, 4:94, 5:0}`, target mean `2.437`, variance `0.776`). Yet `xlm-roberta-base` produced **`Val MSE = 1.6336`** (`2.1×` worse than a constant mean predictor), **`Val MAE = 0.9947`**, and **`F1_hq = 0.0000`** on an unshuffled `50`-doc validation tail—and the post-hoc fixes (`epochs=3`, warmup, shuffle) were never re-run. Worse, because `max(y_train) == 4`, an MSE head estimates $E[Y \mid X] \le 4.0$ and shrinks toward the mean, so thresholding continuous regression at `hq_threshold = 4.0` starves `lv_web_hq` even at 80k docs. In [quality_scorer.py](../../src/runa/data/quality_scorer.py#L164-L267), `_cmd_judge` sequentially takes the first `args.limit` records (no source-stratified sampling), judges `4,000` chars while `xlm-roberta-base` truncates at `512` tokens, and `_cmd_train` saves the last epoch without `load_best_model_at_end=True`.
2. **Synthetic pipeline leaks bad outputs and risks homogenization (`EXP-003`):** In [synthetic_lv.py](../../src/runa/data/synthetic_lv.py#L317-L369), `_cmd_generate` discards `finish_reason` (silently writing truncated `stem_code` outputs, `15%` in `EXP-003`), `verify_synthetic_lv_output()` never checks `english_prose_ratio()`, `_load_source_docs()` loads the entire corpus into RAM (OOM risk alongside vLLM in 48 GB jobs), and HTTP calls lack backoff retries and `flush()`. Furthermore, `30%` of Stable + Cooldown comes from **one FP8 4B-active teacher (`gemma-4-26B-A4B-it`) across only 3 fixed prompt templates**, and [02_hygiene_decontam.sbatch](../../slurm/02_hygiene_decontam.sbatch#L30-L47) skips `EN`/`Code`/`Synth`, omits `Global-MMLU`/`XNLI`, and indexes uncleaned `runa_49k_val_holdout.jsonl` (`5.2%` drop in `EXP-003`).

### 2. Proposed Solutions

* **Solution 2A (Recommended): Nemotron-CC Quantile-Calibrated Ordinal/Expected-Value Scorer + Streaming Multi-Prompt Dual-Teacher Synthetic Pipeline**
  * Draw a source-stratified random judge sample (`50k–80k` docs, `5,000`-doc stratified val split), train `xlm-roberta-base` as a 5-class ordinal/cross-entropy classifier with expected-value scoring ($\hat{y} = \sum_k k p_k$) and `load_best_model_at_end=True`, and assign `lv_web_hq`/`lv_web_mid`/`lv_web_base` via **20-bin quantile calibration** verified to `Val MSE < 0.35`, `Spearman ρ >= 0.82`, and `F1_hq >= 0.65`.
  * Retain clean score-2 prose (`37.8%` of Latvian web) via `lv_web_base` or Nemotron-CC Wikipedia-style rephrasing instead of discarding half the Latvian web.
  * Refactor `synthetic_lv.py` to stream lazily, retry transient vLLM errors with backoff, flush per record, reject `finish_reason == "length"` and `english_prose_ratio > 0.05`, diversify across `12–15` prompt templates and `>=2` teachers (`Gemma 4 26B-A4B-it` FP8 + `Qwen4-35B-A3B-FP8` with `reasoning_effort="none"` / `EuroLLM-22B` FP8), and run decontamination/MinHash across `lv_synth`, `en`, and `code`.
* **Solution 2B: FastText + `xlm-roberta-base` Ensemble Filter Only, Minimal Synthetic (`<= 10%`)**
  * Add a DCLM-style fastText educational classifier ensembled with quantile-calibrated `xlm-roberta-base`, keep synthetic generation under `<= 10%` (Cooldown only) to minimize teacher-artifact risk, and fill the Stable budget with `EN-Edu` + `Code` + `CLARIN-LV` + up to 4 epochs of Latvian web.

### 3. Why This Works & Why **Solution 2A** Is Best

* **Why it works:** NVIDIA's **Nemotron-CC** proved that 20-quantile classifier ensembling + multi-persona synthetic rephrasing/QA/extraction on mid-tier text outperforms aggressive discarding (`FineWeb-Edu`/`DCLM`) on long-horizon scaling by preserving token diversity while raising mean quality. Quantile calibration + softmax expected value eliminates regression-to-the-mean boundary collapse.
* **Why 2A is best:** **2B** avoids synthetic homogenization *only* by surrendering Latvian token volume, capping Latvian share at `<40%` or forcing `>4` epochs at `50B+` scale. **2A** recovers the `~38%` score-2 Latvian web pool, removes single-teacher bias via dual teachers + 12–15 prompts, and eliminates the OOM/truncation/leakage bugs in `synthetic_lv.py`.

---

## Weak Point 3: Zero Model/Eval Feedback Loop Before Corpus Lock-In + Unapplied `R2_sp12` Tokenizer & Unready Loader

### 1. Clearly Stated Problem

`src/runa/model/`, `src/runa/train/`, and `src/runa/eval/` do not exist yet, yet [README.md](../../README.md#L34) and [slurm/README.md](../../slurm/README.md#L66-L105) target full Phase 0B sharding immediately:

1. **Unapplied `R2_sp12` upgrade:** `ADR-003` and `EXP-002b/002c` proved `runa_49k.json` (`R0`) has `1,458` punctuation-attached tokens that break Engram canonicalization (`(self` ≠ ` self`, `2026.gada` ≠ ` gada`), 46-space bloat, `306` Cyrillic tokens, and only `8` special tokens—yet `R2_sp12` + hygiene + `64`/`128` special tokens was never promoted to [tokenizer.py](../../src/runa/data/tokenizer.py#L15-L35), [phase0_data.yaml](../../configs/phase0_data.yaml#L1-L16), [phase0b_pipeline.yaml](../../configs/phase0b_pipeline.yaml#L4), or [06_build_domain_shards.sbatch](../../slurm/06_build_domain_shards.sbatch#L25).
2. **Blind corpus lock-in:** Locking `50B–150B+` tokens without a `v0`/`v1` validation loop means guessing quality thresholds, synthetic ratios, and `49k` vs `65k` vocab without empirical BPB or morphology evidence.
3. **Training-loader bugs in [shards.py](../../src/runa/data/shards.py#L339-L451):** `MultiDomainShardLoader` ignores `self.seed` (strict sequential unshuffled windows), rejects `seq_len` changes in `load_state_dict` (breaking the `2048 → 4096/8192` curriculum), can desync `max_epochs` across ranks when `total_windows % world_size != 0`, and splits documents mid-sequence across shard files.

### 2. Proposed Solutions

* **Solution 3A (Recommended): Thin Vertical Slice + RegMix-Style `200M` Proxy Gate Before Full Sharding**
  * **Gate 1:** Promote `R2_sp12` + `min_frequency=5` + `max_token_length=24` + `64/128` special tokens and train the final frozen tokenizer on `1–2 GB` clean Phase 0B text; fix `shards.py` (doc-aligned flushes, epoch-seeded block permutation using `self.seed`, token-offset cursor resume across `seq_len`, global rank-synchronized `max_epochs`); implement minimal `v0` + `v1 (+Engram)` + `eval/` (domain-split BPB + Latvian diacritic/morphology probes + NIAH).
  * **Gate 2:** Run `2B`-token `200M` proxy ablations on `1× 4× L40S` node (`~2–3h`/run) validating quality quantiles, synthetic mix, and `v0 → v1` gains before launching full multi-week synthetic generation & Stage 6 sharding.
* **Solution 3B: Finish CPU Text-Only Stages 0–3 First, Hold Stage 6 Sharding Until Phase 1 Exists**
  * Execute tokenizer-agnostic CPU Stages `0 → 1 → 2` (and calibrated Stage 3 scoring) across the full web corpus now while holding Stage 6 binary sharding and heavy synthetic generation until `R2_sp12` and Phase 1 exist.

### 3. Why This Works & Why **Solution 3A (+ Parallel CPU Stage 0–2 from 3B)** Is Best

* **Why it works:** **FineWeb-Edu** and **RegMix (ICLR 2025)** showed that `150M–300M` proxy models (`1B–3B` tokens) predict data-mixture and filtering winners at `1B–7B+` scale at `<2%` of flagship cost. Fixing `R2_sp12` and `shards.py` upfront prevents re-tokenizing tens of billions of tokens or debugging silent sequential-data instability.
* **Why 3A (+ parallel CPU Stage 0–2 from 3B) is best:** Because `cpu` and `gpu` SLURM partitions are independent queues, running full CPU staging/dedup/hygiene (`FineWeb-2 + HPLT2 + CulturaX + CLARIN-LV`) *in parallel* while implementing `R2_sp12`, `shards.py` fixes, and Phase 1 `v0`/`v1` wastes zero wall-clock time, supplies the exact `1–2 GB` clean corpus needed for the final `R2_sp12` tokenizer, and gates multi-week `4× L40S` synthetic generation on real `200M` proxy BPB evidence.

---

## Prioritized Execution Sequence

1. **Benchmark & Fix Fabric/Scaling Assumptions (`EXP-005` — Current Gate):** Run `EXP-005a` (CPU data/fleet model) and `EXP-005b` (`2×`/`4× L40S` GPU + admin `fabric_audit` on SLURM) to lock the parallelization & corpus-cap strategy (`1A + 1C`).
2. **Parallel Code & CPU Data Prep:** Promote `R2_sp12` + `64`/`128` special tokens, fix `shards.py` / `quality_scorer.py` / `synthetic_lv.py`, and run CPU Stages `0 → 2` across `FineWeb-2 + HPLT2 + CulturaX + CLARIN-LV`.
3. **Scorer Recalibration & Phase 1 Vertical Slice:** Re-run `EXP-004` (`Val MSE < 0.35`, quantile-calibrated `hq`), freeze final `R2_sp12` tokenizer on `1–2 GB` clean Phase 0B text, and build `src/runa/{model,train,eval}/` (`v0` + `v1 +Engram`).
4. **Proxy Gate → Scale-Out:** Validate filter/synthetic mix on `200M` (`2B` tokens on `4× L40S`), then scale multi-prompt dual-teacher synthetic generation and `v3` pretraining via intra-node DDP/HSDP (`torchao` FP8) + inter-node Streaming DiLoCo with `max_epochs <= 4.0`.
