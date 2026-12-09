# Runa

**Runa** (*Latvian: "speech" / "language"*, echoing *rūna* — etched memory) is an open AI architecture and HPC experimentation lab using a **Latvian-native small language model (300M–1B active parameters + Engram conditional memory)** as its real-world testbed.

The goal is twofold: run clean, reproducible iso-FLOP ablations of modern Transformer architectures, and build practical HPC training recipes that squeeze maximum MFU out of mixed GPU clusters (L40S, A100, H200).

## Architecture Ablation Matrix (Engram-First Hub-and-Spoke)

Instead of chaining unverified attention/depth changes ahead of Engram, we test **Engram first** for Latvian, evaluate remaining mechanisms as **independent spokes**, and compose only Pareto winners on the exact same tokenizer, data shards, and FLOP budget using **domain-split BPB**, **retrieval/morphology probes**, and **Efficiency Ledger metrics** (`tokens/sec`, `MFU`, `total_params`, `KV_cache_bytes/token`):

| Rung | Variant | Core Addition | Notes |
| :--- | :--- | :--- | :--- |
| `v0` | Baseline | Dense Transformer (`RMSNorm`, `RoPE`, `QK-Norm`, `GQA`, `SwiGLU`) | Rock-solid reference implementation with WSD + Muon/AdamW |
| `v1` | `+Engram` | Conditional Memory (First Bet) | DeepSeek-style $O(1)$ hashed $N$-gram tables; **preserves Latvian diacritics** (`ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž`) and uses a zero-WD AdamW group |
| `v2a` | `+Engram +Looped` | Recurrent-Depth Shared Core | `prelude → looped core × R → coda`; Engram stays in fixed prelude/early layers so looping never starves static memory |
| `v2b` | `+DiffAttn` | Differential Attention (v2) | Noise-cancelling attention over standard FlashAttention GQA (no GroupNorm overhead); tested on BPB + NIAH retrieval |
| `v2c` | `+MLA` | Multi-Head Latent Attention | Low-rank KV compression + decoupled RoPE isolated where KV memory matters (long context and `+Engram +Looped +MLA`) |
| `v3` | Flagship | Pareto Composition | Combines only mechanisms that clear the BPB + capability + MFU bar, followed by Phase 4 SFT/DPO |

## Hardware & Systems Targets

* **CPU Dev & Verification:** Tokenizer training, binary shard prep, shape/grad/KV-cache equivalence tests, single-batch overfit, and deterministic resume checks.
* **L40S / A100 Ablations:** Fast single-node and FSDP2 multi-GPU iso-FLOP comparisons (`150M–300M` active parameters).
* **H200 Flagship Run:** `300M–1B` active parameters + Engram in `bf16`/`fp8` with `torch.compile`, FSDP2, WSD (Warmup–Stable–Decay) LR schedule, Muon + AdamW hybrid optimization, and `SIGUSR1` preemption-aware SLURM scripts.

## Data & Language Mix

* **~70% Latvian:** `FineWeb-2` (`lvs_Latn`), HPLT, CulturaX / MADLAD-400, Latvian Wikipedia, OPUS EN↔LV parallel corpora, plus GPU-generated synthetic Latvian educational/STEM/reasoning data.
* **~30% English & Code:** High-quality English (e.g., FineWeb-Edu) + clean code for cross-lingual reasoning transfer.
* **Curation & Scheduling:** Cross-source exact + MinHash/LSH deduplication, GPU quality filtering, and a **WSD two-stage data schedule** reserving Latvian Wikipedia (capped at ≤3–4 total epochs) and top-quality sources for cooldown annealing.

## Status & Roadmap

* **Current Status:** `Phase 0B critical audit complete (ADR-004) — running EXP-005 Problem 1 scaling & L40S fabric benchmarks before full corpus sharding & Phase 1`
* **Blueprint:** See [ROADMAP.md](ROADMAP.md) for the full phased plan (Phases 0–4), directory layout, and hardware matrix.
* **Design Rationale:** See [ADR-001 — Engram-First Training Plan & Ablation Redesign](docs/architecture/001_training_plan_and_ablation_redesign.md), [ADR-002 — Phase 0B Flagship Data Pipeline Spec](docs/architecture/002_phase0b_data_pipeline_spec.md), [ADR-003 — Tokenizer Frontier Research & Upgrade Plan](docs/architecture/003_tokenizer_frontier_research_and_upgrade_plan.md), and [ADR-004 — Critical Audit & Scaling Remediation](docs/architecture/004_critical_audit_and_scaling_remediation.md).
* **Cluster Runbook:** See [slurm/README.md](slurm/README.md) for Singularity container setup and ordered SLURM execution.

## Phase 0 Quickstart (CPU)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. Inspect live FineWeb-2 (lvs_Latn), Latvian Wikipedia, FineWeb-Edu, and Python samples
.venv/bin/python -m runa.data.inspect_samples --config configs/phase0_data.yaml --samples 3

# 2. Train the 49k Latvian-first BPE tokenizer (byte-weighted 70/20/10)
.venv/bin/python -m runa.data.train_tokenizer --config configs/phase0_data.yaml --output data/tokenizer/runa_49k.json

# 3. Benchmark fertility & Engram canonical compression (optionally vs HF tokenizers)
.venv/bin/python -m runa.data.eval_tokenizer --tokenizer data/tokenizer/runa_49k.json --hf-compare Qwen/Qwen2.5-0.5B

# 4. Build train/val binary token shards + manifest.json
.venv/bin/python -m runa.data.build_shards --config configs/phase0_data.yaml --tokenizer data/tokenizer/runa_49k.json --output-dir data/shards
```

## Experiment Log

* Index: [docs/experiments/README.md](docs/experiments/README.md)
* `EXP-002`: [Production 49k Tokenizer vs Qwen4 & Qwen2.5](docs/experiments/002_phase0_runa49k_production_tokenizer.md) (`1.616` vs `2.833` LV holdout fertility — `1.75×` fewer tokens than `Qwen4-35B-A3B` at `5.05×` smaller vocab; `4.929` LV B/tok).
* `EXP-002b/002c`: [R2 Regex & Space-Cap Tokenizer Ablations](docs/experiments/004_phase0_tokenizer_indent_cap_ablation.md) (`R2_sp12` cuts `PunctWords` `1,694 → 3` and recovers `+0.215` Code B/tok with zero LV loss).
* `EXP-003`: [Phase 0B Cluster E2E Smoke & Synthetic LV Bake-Off](docs/experiments/005_phase0b_cluster_e2e_and_synthetic_bakeoff.md) (`Stage 0→1→2→6` verified; `google/gemma-4-26B-A4B-it` on `1× L40S FP8` locked at **`930.6 ok tok/s/GPU`**, `~482M` tok/day across 6 replicas).
* `EXP-004`: [Quality Judge & Distilled Scorer Calibration](docs/experiments/006_phase0b_quality_judge_and_scorer_calibration.md) (`Gemma 4 FP8` judge at `25.3 docs/s`, `0` unparsed; `xlm-roberta-base` beat collapsed `mdeberta-v3-base`, `spearman_rho=0.7143`).
* `EXP-005`: [Problem 1 Data-Supply, Fleet & Multi-Node L40S Scaling Benchmarks](docs/experiments/007_exp005_problem1_scaling_benchmark.md) (Muennighoff effective-token & `6/14/22 L40S` fleet audit + turnkey SLURM `DiLoCo`/`HSDP`/`fabric_audit` GPU suite).

## License

Licensed under the [Apache License 2.0](LICENSE).
