# Runa — Project Blueprint & Roadmap

## 1. Goal & Philosophy

This project is an **open AI architecture & HPC experimentation lab** using a **Latvian-native small language model (SLM)** as the real-world testbed.

* **Primary focus:** Controlled, reproducible iso-FLOP ablations of modern Transformer mechanisms, paired with practical HPC training recipes.
* **Resource assumption:** GPU hours are effectively unlimited, making **Latvian data quality, clean isolation of mechanisms, and BPB-vs-MFU Pareto efficiency**—rather than raw compute—our binding constraints.
* **Testbed:** Training a genuinely capable Latvian-native SLM rather than toy English-only runs.
* **Core rule:** Isolate **one architectural variable or targeted synergy at a time** against a rock-solid baseline on the exact same tokenizer, data shards, and FLOP budget.
* **Architecture & Training Rationale:** See [ADR-001 — Engram-First Training Plan & Ablation Redesign](docs/architecture/001_training_plan_and_ablation_redesign.md) and [ADR-004 — Critical Audit & Scaling Remediation](docs/architecture/004_critical_audit_and_scaling_remediation.md).

## 2. Target Specification

* **Model Scale:** 300M–1B active parameters (+ Engram conditional memory tables), overtrained to `50B–150B+` tokens in the flagship run.
* **Data Mix & Pipeline:**
  * **~70% Latvian:** `FineWeb-2` (`lvs_Latn`), HPLT, CulturaX / MADLAD-400, Latvian Wikipedia, OPUS EN↔LV parallel corpora, plus **GPU-generated synthetic Latvian educational/STEM/reasoning data (`10B–30B+` tokens)** to overcome the raw Latvian web ceiling.
  * **~30% English & Code:** High-quality English (e.g., FineWeb-Edu) + clean code for cross-lingual reasoning, math, and instruction-following transfer.
  * **Quality & Scheduling:** Cross-source exact + MinHash/LSH deduplication and GPU classifier/LLM quality filtering before sharding; **WSD two-stage data schedule** reserving Latvian Wikipedia (capped at ≤3–4 total epochs), OPUS EN↔LV, and top-scored educational/synthetic data for the **WSD Decay (cooldown)** phase.
* **Software Stack:** From-scratch PyTorch core (`torch`, `torch.compile`, FSDP2) + lightweight Hugging Face utilities (`tokenizers`, `datasets`, `safetensors`).

## 3. Architecture Ablation Matrix: Engram-First Hub-and-Spoke

Rather than chaining unverified attention/depth changes ahead of Engram, we isolate mechanisms in a **hub-and-spoke matrix** and compose only the mechanisms that win on the **Efficiency Ledger** (`BPB` + downstream capability + `tokens/sec` / `MFU` + `active_params` + `total_params` incl. Engram + `KV_cache_bytes/token` + `FLOPs/token`):

1. **`v0` Baseline:** Dense Transformer — `RMSNorm`, `RoPE`, `QK-Norm`, `GQA`, `SwiGLU` + WSD + Muon/AdamW.
2. **`v1` `+Engram` (First Major Bet for Latvian):** DeepSeek-style $O(1)$ hashed $N$-gram lookup tables with context-aware gating to offload Latvian subword stem+suffix composition and static memorization from compute layers.
   * **Latvian-specific rule:** When canonicalizing tokens for Engram hashing, normalize **case and whitespace only** — **preserve Latvian diacritics** (`ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž`), because diacritics distinguish distinct words and grammatical forms (`māja`/`maja`, `zāle`/`zale`, `kā`/`ka`).
   * **Sub-ablations:** Diacritic-preserving canonicalization vs. raw token IDs, `2-gram` vs. `2+3-gram`, table budget, and insertion layers.
3. **`v2a` `+Engram +Looped` (Spoke 1 — Static Memory + Recurrent Depth):** Shared core block (`prelude → looped core × R → coda`) paired with Engram so recurrent depth does not starve static memorization.
   * **Placement rule:** Engram resides in the fixed `prelude` (or early fixed layers / `r=0` only), never inside every loop iteration. Uses input injection, sandwich norms, and fixed vs. randomized `R` / BPTT depth ablations.
4. **`v2b` `+DiffAttn` (Spoke 2 — Noise-Cancelling Attention):** v2-style differential attention mapped onto standard GQA FlashAttention (2× query heads sharing KV, subtracting paired outputs without per-head GroupNorm overhead); evaluated on both BPB and synthetic retrieval.
5. **`v2c` `+MLA` & `+Engram +Looped +MLA` (Spoke 3 — KV-Cache Compression):** Low-rank KV compression + decoupled RoPE isolated specifically where KV memory dominates (long context and multi-loop `R×` KV caches, comparing per-loop latent KV vs. shared KV).
6. **`v3` Flagship Composition:** Combine **only** the spokes that clear the BPB + capability + MFU Pareto bar, confirmed across `150M–300M` and `500M–1B+` scales.

### Core Training & Systems Rules

* **Hybrid Optimizer Grouping:** Muon on 2D hidden attention/MLP matrices only; standard AdamW on embeddings/LM head/1D norms/scalars; **dedicated AdamW group with `weight_decay = 0.0`** (and elevated LR) for Engram tables so sparse hash buckets are not decayed when unvisited.
* **Document Packing & Boundary Hygiene:** Reset Engram $N$-gram hashing across `<|bos|>`/`<|eos|>` boundaries, and enforce intra-document causal attention masks (`FlexAttention` / varlen FlashAttention).
* **Context-Length Curriculum:** Train Stable primarily at `seq_len = 2048` for high MFU, then extend to `4096`/`8192+` with RoPE `theta` scaling in late Stable and Cooldown.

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

### Phase 0 — CPU & Data Prep: Latvian Tokenizer & Curated Data Pipeline
* Train a custom Latvian-first BPE tokenizer (`32k–48k` vocab) on the 70/30 LV/EN+Code mix.
* Benchmark token fertility and bytes/token on Latvian text against Llama-3, Qwen, and TildeOpen.
* Run cross-source exact + MinHash/LSH deduplication, GPU quality filtering, and synthetic Latvian educational/reasoning generation; track explicit Stable vs. Cooldown shard mixes (capping LV Wikipedia at ≤3–4 epochs).
* Build sequential binary shard writers (`uint16`/`uint32`, ~100MB–1GB per shard) and a deterministic streaming loader suited for Lustre/GPFS + local NVMe scratch staging.

### Phase 1 — CPU Now: Training Harness & Toy Verification
* Implement `v0` baseline + modular config flags for `Engram`, `Looped`, `DiffAttn`, and `MLA`.
* Build a CPU unit-test suite verifying: tensor shapes, gradient flow (no NaNs or dead parameters), **prefill vs. KV-cache decode equivalence**, **Engram N-gram boundary reset across `<|bos|>`/`<|eos|>`**, **Engram zero-WD optimizer parameter grouping**, **intra-document causal masking**, single-batch overfit convergence, and deterministic checkpoint resume.
* Prepare SLURM templates (`--signal=B:USR1@120` preemption handling, `torchrun`, JSONL/W&B metrics).

### Phase 2 — L40S / A100: Controlled Engram-First Ablations (`~150M–300M` Active, `3B–10B` Tokens/Rung)
* Run iso-FLOP hub-and-spoke comparisons (`v0` → `v1 (+Engram)` → `v2a (+Engram+Looped)` / `v2b (+DiffAttn)` / `v2c (+MLA)` → `v3` composition).
* Evaluate on the full **Efficiency Ledger** (`active_params`, `total_params`, `KV_cache_bytes/token`, `FLOPs/token`, `tokens/sec`, `MFU`) alongside **domain-split validation BPB** (LV web, LV Wiki, EN-Edu, Code, Long-Context `4k`/`8k`), **Latvian diacritic minimal-pair & morphology probes**, and **synthetic NIAH / passkey retrieval probes**.
* Drop or simplify any mechanism whose capability/BPB gain does not justify its MFU or systems cost.

### Phase 3 — A100 / H200: Flagship Latvian SLM (`300M–1B+` Active + Engram, `50B–150B+` Tokens)
* Confirm winning `v3` recipe at scale (`500M–1B+` active) using **WSD** + **Muon / AdamW (zero-WD Engram)**, context-length extension (`2048 → 4096/8192+`), and multi-branch high-quality cooldown annealing.
* Evaluate on domain-split BPB, Latvian diacritic/morphology probes, synthetic NIAH, **Belebele (`lvs_Latn`)**, **FLORES (`EN↔LV`)**, and Global-MMLU / XNLI.
* Publish clean ablation writeups, HPC configs, and base model weights.

### Phase 4 — Post-Training: SFT & Alignment
* Run curated Latvian + English instruction/chat SFT (leveraging the tokenizer's reserved `<|im_start|>` / `<|im_end|>` tokens) plus `EN↔LV` translation and reasoning data.
* Apply DPO / preference optimization (and optional verifiable math/code RL) to deliver a capable, fluent Latvian-native assistant checkpoint.

## 6. HPC Hardware Matrix

| GPU | Capabilities / Limits | Role in This Project |
| :--- | :--- | :--- |
| **V100** (16/32GB) | No native `bf16`, no FlashAttention-2 | Evaluations, dataset filtering/classification, tiny `fp32` sanity checks only |
| **L40S** (`2×` & `4×`/node, PCIe) | Native `bf16` + `fp8` (`733 TFLOP/s`), FlashAttention-2, 48 GB GDDR6, PCIe/Ethernet (no NVLink/IB) | Primary cluster hardware: `1× L40S FP8` synthetic workers (`~931 tok/s/GPU`), `4× L40S` ablations (`150M–300M`), and heterogeneous multi-node training (`300M–1B`) via intra-node DDP/HSDP (`torchao` FP8) + inter-node DiLoCo / Streaming DiLoCo |
| **A100** (40/80GB, NVLink) | `bf16`, FlashAttention-2, fast NVLink/IB | Multi-GPU & multi-node FSDP2 scaling tests (`300M–1B`) |
| **H200** (141GB HBM3e) | Native `fp8`, FlashAttention-3, massive HBM3e bandwidth/capacity | Flagship pretraining run with large micro-batches and HBM-resident / prefetched Engram tables |
