#!/usr/bin/env bash
#SBATCH --job-name=runa_synth_lv
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=23:00:00
#SBATCH --array=0-5
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%A_%a.out

set -euo pipefail
module purge

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
source "$SUBMIT_DIR/slurm/_vllm_launch.sh"
mkdir -p logs "$BEEGFS_ROOT/phase0b/lv_synth" "$NVME_SCRATCH"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

RECIPE="${1:-lv_synth_textbook}"
IN_PATH="${2:-$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid.jsonl}"
MODEL="${3:-google/gemma-4-26B-A4B-it}"
EFFORT="${4:-none}"
NUM_WORKERS="${SLURM_ARRAY_TASK_COUNT:-6}"
WORKER_ID="${SLURM_ARRAY_TASK_ID:-0}"
PORT=$((8000 + WORKER_ID))
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
CONCURRENCY="${CONCURRENCY:-64}"
MAX_TOKENS="${MAX_TOKENS:-2048}"

export VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:---quantization fp8}"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill -TERM "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$NVME_SCRATCH"
}
trap cleanup EXIT USR1

start_vllm_server "$MODEL" "127.0.0.1" "$PORT" "$TP_SIZE" "$MAX_MODEL_LEN"
wait_for_vllm_health "$PORT" "$VLLM_PID"

GEN_ARGS=(
  --input "$IN_PATH"
  --output "$BEEGFS_ROOT/phase0b/lv_synth/${RECIPE}_w${WORKER_ID}.jsonl"
  --recipe "$RECIPE"
  --endpoint "http://127.0.0.1:${PORT}/v1"
  --model "$MODEL"
  --worker-id "$WORKER_ID"
  --num-workers "$NUM_WORKERS"
  --concurrency "$CONCURRENCY"
  --max-tokens "$MAX_TOKENS"
)
if [[ -n "$EFFORT" && "$EFFORT" != "none" ]]; then
  GEN_ARGS+=(--reasoning-effort "$EFFORT")
fi

python -m runa.data.synthetic_lv generate "${GEN_ARGS[@]}"
