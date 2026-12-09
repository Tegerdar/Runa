#!/usr/bin/env bash
#SBATCH --job-name=runa_exp003_bakeoff
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
source "$SUBMIT_DIR/slurm/_vllm_launch.sh"
mkdir -p logs "$BEEGFS_ROOT/phase0b/exp003" "$NVME_SCRATCH"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

MODEL="${1:-Qwen/Qwen4-35B-A3B-FP8}"
TP_SIZE="${2:-2}"
EFFORT="${3:-low}"
RECIPE="${4:-lv_synth_textbook}"
INPUT_PATH="${5:-$BEEGFS_ROOT/phase0b/lv_clean}"
SAMPLES="${6:-200}"
PORT="${7:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
CONCURRENCY="${CONCURRENCY:-16}"
MAX_TOKENS="${MAX_TOKENS:-1536}"
RUN_TAG="${RUN_TAG:-}"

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

SAFE_MODEL="${MODEL//\//__}"
MODEL_SPEC="${MODEL}@http://127.0.0.1:${PORT}/v1"
if [[ -n "$EFFORT" && "$EFFORT" != "none" ]]; then
  MODEL_SPEC="${MODEL_SPEC}@${EFFORT}"
fi

OUT_SUFFIX=""
if [[ -n "$RUN_TAG" ]]; then
  OUT_SUFFIX="_${RUN_TAG}"
fi

python -m runa.data.synthetic_lv bakeoff \
  --input "$INPUT_PATH" \
  --output "$BEEGFS_ROOT/phase0b/exp003/${RECIPE}_${SAFE_MODEL}_${EFFORT}${OUT_SUFFIX}.jsonl" \
  --recipe "$RECIPE" \
  --models "$MODEL_SPEC" \
  --samples "$SAMPLES" \
  --max-tokens "$MAX_TOKENS" \
  --concurrency "$CONCURRENCY"
