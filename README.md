# Runa

**Runa** (*Latvian: "speech" / "language"*, echoing *rūna* — etched memory) is an open AI architecture and HPC experimentation lab using a **Latvian-native small language model (300M–1B active parameters + Engram conditional memory)** as its real-world testbed.

The goal is twofold: run clean, reproducible iso-FLOP ablations of modern Transformer architectures, and build practical HPC training recipes that squeeze maximum MFU out of mixed GPU clusters (L40S, A100, H200).

## Architecture Ablation Ladder

Each architectural mechanism is added one at a time and benchmarked against the previous rung on the exact same tokenizer, data shards, and FLOP budget using **Bits-Per-Byte (BPB)** and **tokens/sec (MFU)**:

| Rung | Variant | Core Addition | Notes |
| :--- | :--- | :--- | :--- |
| `v0` | Baseline | Dense Transformer (`RMSNorm`, `RoPE`, `QK-Norm`, `GQA`, `SwiGLU`) | Rock-solid reference implementation |
| `v1` | `+MLA` | Multi-Head Latent Attention | Low-rank KV compression + decoupled RoPE to shrink KV cache |
| `v2` | `+DiffAttn` | Differential Attention | Noise-cancelling attention (v2-style without GroupNorm overhead for FlashAttention speed) |
| `v3` | `+Looped` | Recurrent-Depth Shared Core | `prelude → looped core × R → coda`; pairs with MLA to keep per-loop KV caches compact |
| `v4` | `+Engram` | Conditional Memory | DeepSeek-style $O(1)$ hashed $N$-gram lookup tables; **preserves Latvian diacritics** (`ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž`) during canonicalization |

## Hardware & Systems Targets

* **CPU Dev & Verification:** Tokenizer training, binary shard prep, shape/grad/KV-cache equivalence tests, single-batch overfit, and deterministic resume checks.
* **L40S / A100 Ablations:** Fast single-node and FSDP2 multi-GPU iso-FLOP comparisons (`150M–300M` active parameters).
* **H200 Flagship Run:** `300M–1B` active parameters + Engram in `bf16`/`fp8` with `torch.compile`, FSDP2, WSD (Warmup–Stable–Decay) LR schedule, Muon + AdamW hybrid optimization, and `SIGUSR1` preemption-aware SLURM scripts.

## Data & Language Mix

* **~70% Latvian:** `FineWeb-2` (`lvs_Latn`), HPLT, CulturaX / MADLAD-400, Latvian Wikipedia, OPUS EN↔LV parallel corpora.
* **~30% English & Code:** High-quality English (e.g., FineWeb-Edu) + clean code for cross-lingual reasoning transfer.

## Status & Roadmap

* **Current Status:** `Phase 0 / Latvian tokenizer & data pipeline`
* See [ROADMAP.md](ROADMAP.md) for the full phased plan, directory layout, and hardware matrix.

## Phase 0 Quickstart (CPU)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. Inspect live FineWeb-2 (lvs_Latn), Latvian Wikipedia, FineWeb-Edu, and Python samples
.venv/bin/python -m runa.data.inspect_samples --config configs/phase0_data.yaml --samples 3

# 2. Train the 32k Latvian-first BPE tokenizer
.venv/bin/python -m runa.data.train_tokenizer --config configs/phase0_data.yaml --output data/tokenizer/runa_32k.json

# 3. Benchmark fertility & Engram canonical compression (optionally vs HF tokenizers)
.venv/bin/python -m runa.data.eval_tokenizer --tokenizer data/tokenizer/runa_32k.json --hf-compare Qwen/Qwen2.5-0.5B

# 4. Build train/val binary token shards + manifest.json
.venv/bin/python -m runa.data.build_shards --config configs/phase0_data.yaml --tokenizer data/tokenizer/runa_32k.json --output-dir data/shards
```

## Experiment Log

* Index: [docs/experiments/README.md](docs/experiments/README.md)
* Latest: [EXP-000 — Phase 0 32k Latvian BPE Tokenizer vs Qwen2.5-0.5B](docs/experiments/000_phase0_tokenizer_benchmark.md) (`1.90` vs `3.40` LV fertility, `4.13` vs `2.31` LV bytes/token, `-21.9%` Engram canonical reduction).

## License

Licensed under the [Apache License 2.0](LICENSE).
