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

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
source "$SUBMIT_DIR/slurm/_vllm_launch.sh"
mkdir -p logs "$NVME_SCRATCH"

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

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill -TERM "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$NVME_SCRATCH"
}
trap cleanup EXIT USR1

start_vllm_server "$MODEL" "0.0.0.0" "$PORT" "$TP_SIZE" "$MAX_MODEL_LEN"
wait "$VLLM_PID"
