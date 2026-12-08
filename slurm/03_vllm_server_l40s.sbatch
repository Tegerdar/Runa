#!/usr/bin/env bash
#SBATCH --job-name=runa_vllm_l40s
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

MODEL="${1:-Qwen/Qwen4-35B-A3B-FP8}"
TP_SIZE="${2:-2}"
PORT="${3:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

trap 'echo "Caught SIGUSR1, shutting down vLLM cleanly"; kill -TERM "${VLLM_PID:-0}" 2>/dev/null || true' USR1

VLLM_ARGS=(
  "$MODEL"
  --host 0.0.0.0
  --port "$PORT"
  --tensor-parallel-size "$TP_SIZE"
  --gpu-memory-utilization 0.92
  --max-model-len "$MAX_MODEL_LEN"
  --trust-remote-code
)
if [[ "$TP_SIZE" -gt 1 ]]; then
  VLLM_ARGS+=(--disable-custom-all-reduce)
fi
case "${MODEL,,}" in
  *gemma-4*) VLLM_ARGS+=(--reasoning-parser gemma4) ;;
  *qwen4*) VLLM_ARGS+=(--reasoning-parser qwen4) ;;
esac
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  read -r -a _EXTRA_ARR <<< "$VLLM_EXTRA_ARGS"
  VLLM_ARGS+=("${_EXTRA_ARR[@]}")
fi

vllm serve "${VLLM_ARGS[@]}" &
VLLM_PID=$!
wait "$VLLM_PID"
