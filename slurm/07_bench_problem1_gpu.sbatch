#!/usr/bin/env bash
#SBATCH --job-name=runa_exp005b_gpu
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/bench/exp005b" "$NVME_SCRATCH/triton_cache" "$NVME_SCRATCH/inductor_cache"
trap 'rm -rf "$NVME_SCRATCH"' EXIT

export TRITON_CACHE_DIR="$NVME_SCRATCH/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$NVME_SCRATCH/inductor_cache"
export TMPDIR="$NVME_SCRATCH"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

MODEL_PRESET="${1:-1b}"
SEQ_LEN="${2:-2048}"
MICRO_BATCH="${3:-4}"
STEPS="${4:-30}"
USE_COMPILE="${USE_COMPILE:-1}"
OUT_JSONL="$BEEGFS_ROOT/bench/exp005b/gpu_bench_${MODEL_PRESET}_${SLURM_JOB_ID}.jsonl"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
BASE_PORT=$((29500 + (SLURM_JOB_ID % 1000)))
GPUS_PER_NODE=$(echo "${SLURM_GPUS_ON_NODE:-2}" | grep -oE '[0-9]+' | head -n1)
CASE_IDX=0

_launch_torchrun() {
  local port="$1"
  local rdzv_id="$2"
  local mode="$3"
  shift 3
  srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 \
    torchrun \
      --nnodes="$SLURM_NNODES" \
      --nproc_per_node="$GPUS_PER_NODE" \
      --rdzv_backend=c10d \
      --rdzv_id="$rdzv_id" \
      --rdzv_endpoint="${MASTER_ADDR}:${port}" \
      -m runa.bench.bench_problem1_gpu \
      --mode "$mode" \
      --model-preset "$MODEL_PRESET" \
      --seq-len "$SEQ_LEN" \
      --micro-batch "$MICRO_BATCH" \
      --steps "$STEPS" \
      --output-json "$OUT_JSONL" \
      "$@"
}

run_case() {
  local mode="$1"
  shift
  CASE_IDX=$((CASE_IDX + 1))
  local port=$((BASE_PORT + CASE_IDX))
  local rdzv_id="${SLURM_JOB_ID}_${CASE_IDX}"

  echo "=== [EXP-005b case=${CASE_IDX}] mode=${mode} preset=${MODEL_PRESET} gpus/node=${GPUS_PER_NODE} ==="
  if [[ "$USE_COMPILE" == "1" ]]; then
    if _launch_torchrun "$port" "$rdzv_id" "$mode" --compile "$@"; then
      return 0
    fi
    echo "WARN: mode=${mode} failed with --compile; retrying eager mode without --compile..."
    CASE_IDX=$((CASE_IDX + 1))
    port=$((BASE_PORT + CASE_IDX))
    rdzv_id="${SLURM_JOB_ID}_${CASE_IDX}"
  fi

  if ! _launch_torchrun "$port" "$rdzv_id" "$mode" "$@"; then
    echo "WARN: mode=${mode} failed in eager mode as well; continuing matrix."
  fi
}

# Isolate parallelism vs precision across a clean 6-case matrix
run_case fsdp2_bf16 --precision bf16 --grad-accum 1 --run-tag baseline_bf16
run_case hsdp_gradaccum_fp8 --precision bf16 --grad-accum 4 --run-tag sol1b_bf16_ga4
run_case diloco_ddp_fp8 --precision bf16 --grad-accum 1 --diloco-inner-steps 30 --run-tag sol1a_bf16_H30
run_case hsdp_gradaccum_fp8 --precision fp8 --grad-accum 4 --run-tag sol1b_fp8_ga4
run_case diloco_ddp_fp8 --precision fp8 --grad-accum 1 --diloco-inner-steps 30 --run-tag sol1a_fp8_H30
run_case streaming_diloco_ddp_fp8 --precision fp8 --grad-accum 1 --streaming-fragments 4 --run-tag sol1a_stream_fp8_P4

echo "=== Completed EXP-005b GPU Matrix -> $OUT_JSONL ==="
python - "$OUT_JSONL" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.exists():
    print("No JSONL output recorded.")
    sys.exit(0)

rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
print("\n| Run Tag | Mode | Prec | Comp | World | tok/s/GPU | Total tok/s | MFU (%) | Comm (%) | p50 (ms) | VRAM (GB) |")
print("| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in rows:
    print(
        f"| `{r.get('run_tag', '')}` | `{r['mode']}` | `{r['precision']}` | {r['compiled']} | "
        f"{r['world_size']} | {r['tokens_per_sec_per_gpu']} | {r['tokens_per_sec_total']} | "
        f"{r['mfu_pct']} | {r['comm_overhead_pct']} | {r['step_ms_p50']} | {r['peak_vram_gb']} |"
    )
PY
