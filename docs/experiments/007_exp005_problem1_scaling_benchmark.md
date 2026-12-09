# EXP-005: Problem 1 Data-Supply, Fleet & Multi-Node L40S Scaling Benchmarks

* **Date:** 2026-12-09
* **Git Base Commit:** `1152fdd` (plus [ADR-004](../architecture/004_critical_audit_and_scaling_remediation.md) and [src/runa/bench/](../../src/runa/bench/))
* **Part A Hardware (`EXP-005a` Executed):** 12-core CPU, 15 GiB RAM (`.venv`, Python `3.15.2`)
* **Part B Target Hardware (`EXP-005b` Turnkey Cluster Suite):** SLURM `3 × 2× L40S` (`46 GB` PCIe) → expanding with `4× L40S` nodes

---

## Part A: Data-Supply, Muennighoff Epoch & Fleet Wall-Clock Benchmark (`EXP-005a` — Executed)

### 1. Exact Command & Results Artifact

```bash
.venv/bin/python -m runa.bench.bench_problem1_data \
  --output-json data/bench/exp005a_problem1_data.json
```

* **Artifact:** `data/bench/exp005a_problem1_data.json` (gitignored under `/data/`)
* **Model & Yield Anchors:**
  * Muennighoff et al. (2023 / JMLR) effective-token equation with $R_D^* = 15.387$: $D_{\text{eff}} = U_D \left(1 + R_D^* \left(1 - e^{-(D/U_D - 1)/R_D^*}\right)\right)$ for $D > U_D$.
  * Official `FineWeb-2` (`lvs_Latn`, `33.36 GB`) + `HPLT 2.0` (`lvs-Latn` cleaned, `27.43 GB`) + `EXP-003` dedup (`-41.5%`), hygiene/decontam (`-7.5%`), and `EXP-004` quality tiers (`39.9%` mid, `9.4%` HQ, `37.8%` score-2) + `CLARIN-LV/LNCC` (`2.6B` native tokens in `base`/`optimistic`, `2.0B` in `pessimistic`).
  * Synthetic throughput fixed at `EXP-003` measured **`930.6 ok tok/s/GPU`** (`google/gemma-4-26B-A4B-it` on `1× L40S FP8`).
  * Fleet MFU values below are **modeled pre-GPU analytical estimates** for a `1B`-active Dense Transformer (`6 * N * D` FLOPs, L40S `362 TFLOP/s` BF16 / `733 TFLOP/s` FP8) to be calibrated by `EXP-005b`.

### 2. Muennighoff Effective-Token & Epoch Comparison (`Base` Scenario)

| Config | Drawn (B) | Eff Total (B) | Wasted (B) | Real-LV Drawn / Eff (B) | Real-LV Eff | Max LV Epoch (Domain) | Synth (B) | LV Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_current_100b` | `100.0` | `88.67` | `11.33` | `39.37 / 28.03` | `71.2%` | **`25.02×`** (`lv_web_hq`) | `30.32` | `69.7%` |
| **`sol_1a_diloco_100b`** | `100.0` | **`97.98`** | `2.02` | `33.84 / 31.82` | **`94.0%`** | **`4.00×`** (`lv_clarin`) | `20.98` | `54.8%` |
| `sol_1a_diloco_50b` | `50.0` | `49.64` | `0.36` | `18.13 / 17.76` | `98.0%` | `4.00×` (`lv_web_hq`) | `10.00` | `56.2%` |
| `sol_1b_hsdp_sync_30b` | `30.0` | `29.67` | `0.33` | `9.68 / 9.35` | `96.6%` | `4.00×` (`lv_web_hq`) | `3.12` | `42.7%` |
| `sol_1c_fabric_uncapped_100b` | `100.0` | `88.67` | `11.33` | `39.37 / 28.03` | `71.2%` | `25.02×` (`lv_web_hq`) | `30.32` | `69.7%` |
| `sol_1a_plus_1c_100b` | `100.0` | **`97.98`** | `2.02` | `33.84 / 31.82` | **`94.0%`** | `4.00×` (`lv_clarin`) | `20.98` | `54.8%` |

### 3. Supply Sensitivity (`Pessimistic` vs. `Optimistic`)

| Scenario | Config | Eff Total (B) | Wasted (B) | Real-LV Eff | Max LV Epoch | Synth (B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `pessimistic` | `baseline_current_100b` / `sol_1c_fabric_uncapped_100b` | `85.86` | `14.14` | `64.0%` | **`32.59×`** (`lv_web_hq`) | `30.36` |
| `pessimistic` | **`sol_1a_diloco_100b`** | **`98.11`** | **`1.89`** | **`93.2%`** | **`4.00×`** (`lv_clarin`) | `23.06` |
| `pessimistic` | `sol_1a_diloco_50b` | `49.44` | `0.56` | `96.8%` | `4.00×` (`lv_web_hq`) | `10.20` |
| `pessimistic` | `sol_1b_hsdp_sync_30b` | `29.56` | `0.44` | `95.2%` | `4.00×` (`lv_web_hq`) | `3.22` |
| `optimistic` | `baseline_current_100b` / `sol_1c_fabric_uncapped_100b` | `91.40` | `8.60` | `78.2%` | **`18.01×`** (`lv_web_hq`) | `30.25` |
| `optimistic` | **`sol_1a_diloco_100b`** | **`98.40`** | **`1.60`** | **`95.4%`** | **`4.00×`** (`lv_clarin`) | `20.63` |
| `optimistic` | `sol_1a_diloco_50b` | `49.76` | `0.24` | `98.7%` | `3.18×` (`lv_web_hq`) | `9.88` |
| `optimistic` | `sol_1b_hsdp_sync_30b` | `29.83` | `0.17` | `98.3%` | `2.90×` (`lv_web_hq`) | `3.12` |

### 4. Fleet Wall-Clock & Billing Comparison (`1B` Active, Modeled Pre-GPU MFU)

| Fleet | Config | Train GPUs (Util) | Prec / MFU | Synth Days | Train Days | Total Serial (d) | Core-H (`k`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `current_6x` (`3×2`) | `baseline_current_100b` | `6` (`100%`) | `bf16` / `24%` | `62.9` | `13.3` | `76.2` | `131.6` |
| `current_6x` (`3×2`) | `sol_1a_diloco_100b` | `6` (`100%`) | `fp8` / `42%` | `43.5` | `3.8` | `47.2` | `81.6` |
| `current_6x` (`3×2`) | `sol_1a_diloco_50b` | `6` (`100%`) | `fp8` / `42%` | `20.7` | `1.9` | `22.6` | `39.1` |
| `current_6x` (`3×2`) | `sol_1b_hsdp_sync_30b` | `6` (`100%`) | `fp8` / `34%` | `6.5` | `1.4` | `7.9` | `13.6` |
| `mid_14x` (`3×2 + 2×4`) | `baseline_current_100b` | `8` (`57%`) | `bf16` / `18%` | `26.9` | `13.3` | `40.3` | `139.3` |
| `mid_14x` (`3×2 + 2×4`) | **`sol_1a_diloco_100b`** | **`14` (`100%`)** | `fp8` / `41%` | `18.6` | `1.6` | **`20.3`** | **`81.8`** |
| `mid_14x` (`3×2 + 2×4`) | `sol_1a_diloco_50b` | `14` (`100%`) | `fp8` / `41%` | `8.9` | `0.8` | `9.7` | `39.1` |
| `mid_14x` (`3×2 + 2×4`) | `sol_1b_hsdp_sync_30b` | `8` (`57%`) | `fp8` / `30%` | `2.8` | `1.2` | `4.0` | `13.9` |
| `mid_14x` (`3×2 + 2×4`) | `sol_1c_fabric_uncapped_100b` | `8` (`57%`) | `fp8` / `38%` | `26.9` | `3.1` | `30.1` | `115.8` |
| `expanded_22x` (`3×2 + 4×4`) | `baseline_current_100b` | `16` (`73%`) | `bf16` / `16%` | `17.1` | `7.5` | `24.6` | `143.1` |
| `expanded_22x` (`3×2 + 4×4`) | **`sol_1a_diloco_100b`** | **`22` (`100%`)** | `fp8` / `40%` | `11.9` | `1.1` | **`12.9`** | **`82.0`** |
| `expanded_22x` (`3×2 + 4×4`) | `sol_1a_diloco_50b` | `22` (`100%`) | `fp8` / `40%` | `5.7` | `0.5` | `6.2` | `39.2` |
| `expanded_22x` (`3×2 + 4×4`) | `sol_1b_hsdp_sync_30b` | `16` (`73%`) | `fp8` / `28%` | `1.8` | `0.6` | `2.4` | `14.1` |
| `expanded_22x` (`3×2 + 4×4`) | `sol_1a_plus_1c_100b` | `22` (`100%`) | `fp8` / `44%` | `11.9` | `1.0` | `12.8` | `81.3` |

### 5. Key Takeaways from `EXP-005a`

1. **Hardware/fabric optimization alone (`1C`) cannot fix the data problem:** `sol_1c_fabric_uncapped_100b` still repeats `lv_web_hq` **`25.0×`** (`32.6×` pessimistic) and wastes **`11.33B`** (`14.14B` pessimistic) tokens on diminishing returns.
2. **Solution `1A` recovers `+9.31B` (`+12.26B` pessimistic) effective tokens at `100B` while cutting cluster wall-clock nearly in half:** Capping real LV domains at `4.0×` + ingesting `CLARIN-LV` + keeping score-2 web lifts real-LV efficiency from `71.2% → 94.0%`, cuts synthetic demand from `30.32B → 20.98B`, utilizes `100%` of heterogeneous `2×` + `4×` L40S GPUs (`20.3d` vs `40.3d` on 14 GPUs; `12.9d` vs `24.6d` on 22 GPUs), and cuts `Core-H` consumption by **`~41%–43%`** (`~82k` vs `~139–143k`).
3. **Solution `1B` is a clean fast fallback (`2.4–4.0d`) but sacrifices scale and fleet utilization:** Limiting to homogeneous `4× L40S` nodes strands all `6` existing `2× L40S` GPUs during training and caps real-LV effective exposure at `9.35B` vs `31.82B` in `1A`.

---

## Part B: Cluster GPU & Admin Fabric Benchmark Matrix (`EXP-005b` — Ready to Run on SLURM)

Run these two turnkey SLURM scripts ([07b_bench_problem1_net_admin.sbatch](../../slurm/07b_bench_problem1_net_admin.sbatch) and [07_bench_problem1_gpu.sbatch](../../slurm/07_bench_problem1_gpu.sbatch)) on your `2× L40S` nodes now and again when `4× L40S` nodes arrive to replace modeled MFU values with measured cluster numbers:

```bash
# 1. Admin PCIe P2P / RoCEv2 A/B fabric audit (default P2P=1/IB=1 vs P2P=0/IB=1 vs P2P=0/IB=0)
./slurm/submit.sh slurm/07b_bench_problem1_net_admin.sbatch

# 2. Multi-node training throughput & MFU comparison (1B active preset, seq_len=2048, mb=4)
./slurm/submit.sh slurm/07_bench_problem1_gpu.sbatch 1b 2048 4 30

# 3. Repeat on 4x L40S nodes once online:
./slurm/submit.sh --nodes=2 --gres=gpu:4 slurm/07b_bench_problem1_net_admin.sbatch
./slurm/submit.sh --nodes=2 --gres=gpu:4 slurm/07_bench_problem1_gpu.sbatch 1b 2048 4 30
```

### Measured GPU Results Ledger (To Be Populated From Cluster JSONL)

| Mode | Solution | Nodes × GPUs | Precision | `tok/s/GPU` | Total `tok/s` | MFU (%) | Comm Overhead (%) | Peak VRAM (GB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `fsdp2_bf16` | Baseline | `pending` | `bf16` | — | — | — | — | — |
| `hsdp_gradaccum_fp8` | Sol 1B | `pending` | `fp8` | — | — | — | — | — |
| `diloco_ddp_fp8` | Sol 1A | `pending` | `fp8` | — | — | — | — | — |
| `streaming_diloco_ddp_fp8` | Sol 1A-Stream | `pending` | `fp8` | — | — | — | — | — |
