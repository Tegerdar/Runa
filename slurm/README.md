# SLURM Cluster Runbook (Phase 0B)

Target cluster: **SLURM + BeeGFS HPC Cluster**
- Partitions: `cpu` and `gpu` (`24:00:00` max walltime; `2× NVIDIA L40S` 46 GB GPUs per GPU node, local `/scratch` NVMe RAID, shared BeeGFS home).
- Billing: `1 CPU core-hr = 1 Core H`, `1 GPU-hr = 12 Core H`.

## 1. One-Time Cluster Setup

1. **Pull latest repo & copy gitignored Phase 0A tokenizer artifacts from your local machine:**
   ```bash
   # On your local machine:
   rsync -avP <local-repo>/data/tokenizer/runa_49k.json \
              <local-repo>/data/tokenizer/runa_49k_val_holdout.jsonl \
              <username>@<cluster-login-host>:~/Runa/data/tokenizer/
   ```

2. **Create Python 3.12 `.venv` via `uv` on the cluster login node (CUDA 12.4/12.8 compatible):**
   ```bash
   cd ~/Runa && git pull
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install -e ".[data,train,dev]" huggingface_hub transformers accelerate vllm
   pytest -q
   ```

3. **Save Hugging Face token (for gated datasets like CulturaX, FLORES+, StarCoder):**
   ```bash
   hf auth login
   ```

4. **Create `slurm/cluster.env` (gitignored):**
   ```bash
   cp slurm/cluster.env.example slurm/cluster.env
   # Verify your active SLURM account and update SLURM_ACCOUNT in slurm/cluster.env:
   sacctmgr show assoc user="$USER" format=account%30,partition%15,qos%20
   ```

## 1b. Singularity vLLM Containers (Recommended for GPU Jobs)

Running `vllm serve` inside Singularity isolates it from host OS compiler/header differences, ships `nvcc` + FlashInfer kernels, and provides Day-0 support for `Qwen4`:

```bash
# Pull images on a CPU compute node (stages temp/cache on local /scratch):
./slurm/submit.sh --mem=32G slurm/00b_pull_vllm_sif.sbatch docker://vllm/vllm-openai:latest
./slurm/submit.sh --mem=32G slurm/00b_pull_vllm_sif.sbatch docker://vllm/vllm-openai:qwen4

# Optionally set VLLM_SIF in slurm/cluster.env, or pass it per-job:
VLLM_SIF="$HOME/runa_data/containers/vllm-openai_latest.sif" \
  VLLM_EXTRA_ARGS="--quantization fp8" CONCURRENCY=64 \
  ./slurm/submit.sh --gres=gpu:1 --cpus-per-task=4 --mem=48G \
  slurm/03b_exp003_bakeoff.sbatch google/gemma-4-26B-A4B-it 1 none lv_synth_textbook
```

## 2. Smoke Test Before Full Corpus Runs (Recommended)

Run a small `5,000`-doc test per Latvian web source first to verify staging → dedup → hygiene/decontam end-to-end for `< 5 Core H`:

```bash
jid0=$(./slurm/submit.sh --parsable --time=00:30:00 slurm/00_stage_sources.sbatch --buckets latvian_web --max-docs 5000)
jid1=$(./slurm/submit.sh --parsable --dependency=afterok:$jid0 --cpus-per-task=8 --mem=32G --time=00:30:00 slurm/01_dedup_lv.sbatch)
./slurm/submit.sh --dependency=afterok:$jid1 --array=0-1 --time=00:20:00 slurm/02_hygiene_decontam.sbatch
```

## 3. Full Phase 0B Execution Order

Submit everything through `./slurm/submit.sh` (sources `slurm/cluster.env` and passes `--account="$SLURM_ACCOUNT"`):

1. **Stage raw Latvian web Parquets (`FineWeb-2`, `HPLT2.0`, `CulturaX`; pass `--overwrite` if replacing smoke data):**
   ```bash
   jid0=$(./slurm/submit.sh --parsable slurm/00_stage_sources.sbatch --buckets latvian_web --overwrite --skip-unavailable)
   ```
2. **Global MinHash-LSH dedup + Gopher filters (runs locally on 1 fat `cpu` node with `/scratch`):**
   ```bash
   jid1=$(./slurm/submit.sh --parsable --dependency=afterok:$jid0 slurm/01_dedup_lv.sbatch)
   ```
3. **Latvian diacritic/repetition hygiene + 13-gram decontamination (8-way CPU array):**
   ```bash
   jid2=$(./slurm/submit.sh --parsable --dependency=afterok:$jid1 slurm/02_hygiene_decontam.sbatch)
   ```
4. **EXP-003 Synthetic Generator Bake-Off (`1× L40S FP8` winner locked: `google/gemma-4-26B-A4B-it`):**
   ```bash
   VLLM_SIF="$HOME/runa_data/containers/vllm-openai_latest.sif" \
     VLLM_EXTRA_ARGS="--quantization fp8" CONCURRENCY=128 \
     ./slurm/submit.sh --gres=gpu:1 --cpus-per-task=4 --mem=48G \
     slurm/03b_exp003_bakeoff.sbatch google/gemma-4-26B-A4B-it 1 none lv_synth_textbook
   ```
5. **Distilled Quality Classifier (`judge` 80k on `1× L40S FP8` → `train` `xlm-roberta-base` → `score` into `lv_web_mid` / `lv_web_hq`):**
   ```bash
   jid3=$(VLLM_SIF="$HOME/runa_data/containers/vllm-openai_latest.sif" \
     ./slurm/submit.sh --parsable --dependency=afterok:$jid2 slurm/04_quality_distill_and_score.sbatch judge)
   jid4=$(./slurm/submit.sh --parsable --dependency=afterok:$jid3 slurm/04_quality_distill_and_score.sbatch train)
   jid5=$(./slurm/submit.sh --parsable --dependency=afterok:$jid4 slurm/04_quality_distill_and_score.sbatch score)
   ```
6. **Synthetic Latvian Amplification (6× `1× L40S FP8` replicas via `--array=0-5` across 3 GPU nodes):**
   ```bash
   VLLM_SIF="$HOME/runa_data/containers/vllm-openai_latest.sif" \
     ./slurm/submit.sh --dependency=afterok:$jid5 slurm/05_synthetic_lv_array.sbatch lv_synth_textbook "$HOME/runa_data/phase0b/lv_scored/lv_web_mid.jsonl"
   ```
7. **Stage Curated / EN / Code + Build `RUNA0001` Binary Shards:**
   ```bash
   ./slurm/submit.sh slurm/00_stage_sources.sbatch --buckets latvian_curated english code --overwrite --skip-unavailable
   ./slurm/submit.sh slurm/06_build_domain_shards.sbatch lv_web_hq "$HOME/runa_data/phase0b/lv_scored/lv_web_hq.jsonl"
   ```

## 4. `EXP-005b`: Problem 1 Multi-Node L40S Scaling & Admin Fabric Benchmarks

Benchmark `fsdp2_bf16` (Baseline), `hsdp_gradaccum_fp8` (Solution 1B), `diloco_ddp_fp8` / `streaming_diloco_ddp_fp8` (Solution 1A), and `fabric_audit` (Solution 1C) on your real `2× L40S` or upcoming `4× L40S` nodes:

```bash
# 1. Admin PCIe P2P / RoCEv2 fabric audit across 2 nodes (currently 2x L40S/node):
./slurm/submit.sh slurm/07b_bench_problem1_net_admin.sbatch

# 2. Multi-node training throughput & MFU benchmark (1B active preset):
./slurm/submit.sh slurm/07_bench_problem1_gpu.sbatch 1b 2048 4 30

# 3. Once 4x L40S nodes are online, override --gres=gpu:4 (and optionally --nodes=3):
./slurm/submit.sh --nodes=2 --gres=gpu:4 slurm/07b_bench_problem1_net_admin.sbatch
./slurm/submit.sh --nodes=2 --gres=gpu:4 slurm/07_bench_problem1_gpu.sbatch 1b 2048 4 30
```
