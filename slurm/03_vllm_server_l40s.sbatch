#!/usr/bin/env bash
#SBATCH --job-name=runa_vllm_l40s
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"

MODEL="${1:-Qwen/Qwen4-35B-A3B-FP8}"
TP_SIZE="${2:-2}"
PORT="${3:-8000}"

trap 'echo "Caught SIGUSR1, shutting down vLLM cleanly"; kill -TERM "${VLLM_PID:-0}" 2>/dev/null || true' USR1

vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --gpu-memory-utilization 0.92 &
VLLM_PID=$!
wait "$VLLM_PID"
