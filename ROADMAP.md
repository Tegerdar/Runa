# Runa — Project Blueprint & Roadmap

## 1. Goal & Philosophy

This project is an **open AI architecture & HPC experimentation lab** using a **Latvian-native small language model (SLM)** as the real-world testbed.

* **Primary focus:** Controlled, reproducible iso-FLOP ablations of modern Transformer mechanisms, paired with practical HPC training recipes.
* **Testbed:** Training a genuinely capable Latvian-native SLM rather than toy English-only runs.
* **Core rule:** Change **one architectural variable at a time** against a rock-solid baseline on the exact same tokenizer, data shards, and FLOP budget.

## 2. Target Specification

* **Model Scale:** 300M–1B active parameters (+ Engram conditional memory tables).
* **Data Mix:**
  * **~70% Latvian:** `FineWeb-2` (`lvs_Latn`), HPLT, CulturaX / MADLAD-400, Latvian Wikipedia, OPUS EN↔LV parallel corpora.
  * **~30% English & Code:** High-quality English (e.g., FineWeb-Edu) + clean code for cross-lingual reasoning, math, and instruction-following transfer.
* **Software Stack:** From-scratch PyTorch core (`torch`, `torch.compile`, FSDP2) + lightweight Hugging Face utilities (`tokenizers`, `datasets`, `safetensors`).

## 3. Architecture Ablation Ladder

Every step is benchmarked against the previous rung using **Bits-Per-Byte (BPB)** and **tokens/sec (MFU)**:

1. **`v0` Baseline:** Dense Transformer — `RMSNorm`, `RoPE`, `QK-Norm`, `GQA`, `SwiGLU`.
2. **`v1` +MLA (Multi-Head Latent Attention):** Low-rank KV compression + decoupled RoPE to drastically shrink the KV cache.
3. **`v2` +DiffAttn (Differential Attention):** Noise-cancelling differential attention (preferring the v2-style formulation without per-head GroupNorm overhead so FlashAttention remains fast).
4. **`v3` +Looped (Recurrent Depth):** Shared core block (`prelude → looped core × R → coda`) to trade extra compute for effective depth without bloating parameter count. Pairs directly with MLA to keep per-loop KV caches compact.
5. **`v4` +Engram (Conditional Memory):** DeepSeek-style $O(1)$ hashed $N$-gram lookup tables with context-aware gating to offload static memorization from compute layers.
   * **Latvian-specific rule:** When canonicalizing tokens for Engram hashing, normalize **case and whitespace only** — **preserve Latvian diacritics** (`ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž`), because diacritics distinguish distinct words and grammatical forms.

## 4. Planned Repository Layout

```text
├── configs/        # Model, data, and training YAML/Python configs
├── docs/           # Experiment logs, ablation reports, HPC notes
├── slurm/          # SLURM job scripts (SIGUSR1 preemption, multi-node torchrun)
├── src/
│   └── runa/
│       ├── data/   # FineWeb-2 ingestion, tokenizer training, uint16/uint32 shards, streaming loader
│       ├── eval/   # BPB evaluator, Belebele (lvs_Latn), FLORES (EN↔LV), throughput/MFU bench
│       ├── model/  # Modular Transformer blocks behind clean config flags
│       └── train/  # Training loop, WSD LR schedule, Muon+AdamW, FSDP2, async checkpointing
└── tests/          # CPU sanity checks (shapes, grads, KV-cache equivalence, overfit, resume)
```

## 5. Phased Execution Roadmap

### Phase 0 — CPU Now: Latvian Tokenizer & Data Pipeline
* Train a custom Latvian-first BPE tokenizer (`32k–48k` vocab) on the 70/30 LV/EN+Code mix.
* Benchmark token fertility and bytes/token on Latvian text against Llama-3, Qwen, and TildeOpen.
* Build sequential binary shard writers (`uint16`/`uint32`, ~100MB–1GB per shard) and a deterministic streaming loader suited for Lustre/GPFS + local NVMe scratch staging.

### Phase 1 — CPU Now: Training Harness & Toy Verification
* Implement `v0` baseline + modular config flags for `MLA`, `DiffAttn`, `Looped`, and `Engram`.
* Build a CPU unit-test suite verifying: tensor shapes, gradient flow (no NaNs or dead parameters), **prefill vs. KV-cache decode equivalence**, single-batch overfit convergence, and deterministic checkpoint resume.
* Prepare SLURM templates (`--signal=B:USR1@120` preemption handling, `torchrun`, JSONL/W&B metrics).

### Phase 2 — L40S / A100: Controlled Ablations (~150M–300M Active Params)
* Run iso-FLOP comparisons along the ladder (`v0` → `v1` → `v2` → `v3` → `v4`).
* Track both **validation BPB** and **MFU / tokens-per-second**; drop or simplify any mechanism whose throughput penalty outweighs its BPB gain.

### Phase 3 — A100 / H200: Flagship Latvian SLM (300M–1B Active + Engram)
* Full pretraining using a **WSD (Warmup–Stable–Decay)** learning rate schedule + **Muon (2D matrices) / AdamW** hybrid optimizer, followed by high-quality cooldown annealing.
* Evaluate on held-out Latvian BPB, **Belebele (`lvs_Latn`)**, and **FLORES (EN↔LV)**.
* Publish clean ablation writeups, HPC configs, and model weights.

## 6. HPC Hardware Matrix

| GPU | Capabilities / Limits | Role in This Project |
| :--- | :--- | :--- |
| **V100** (16/32GB) | No native `bf16`, no FlashAttention-2 | Evaluations, dataset filtering/classification, tiny `fp32` sanity checks only |
| **L40S** (48GB, PCIe) | Native `bf16` + `fp8`, FlashAttention-2, PCIe interconnect | Fast single-GPU / single-node ablations (`100M–300M`) and synthetic data prep; avoid multi-node TP |
| **A100** (40/80GB, NVLink) | `bf16`, FlashAttention-2, fast NVLink/IB | Multi-GPU & multi-node FSDP2 scaling tests (`300M–1B`) |
| **H200** (141GB HBM3e) | Native `fp8`, FlashAttention-3, massive HBM3e bandwidth/capacity | Flagship pretraining run with large micro-batches and HBM-resident / prefetched Engram tables |
