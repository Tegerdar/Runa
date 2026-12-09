#!/usr/bin/env bash
#SBATCH --job-name=runa_quality_scorer
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
source "$SUBMIT_DIR/slurm/_vllm_launch.sh"
mkdir -p logs "$BEEGFS_ROOT/phase0b/scorer" "$BEEGFS_ROOT/phase0b/lv_scored" "$NVME_SCRATCH"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

MODE="${1:-score}"  # judge | train | score
IN_PATH="${2:-$BEEGFS_ROOT/phase0b/lv_clean}"
JUDGE_MODEL="${3:-google/gemma-4-26B-A4B-it}"
PORT="${4:-8000}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
JUDGE_LIMIT="${JUDGE_LIMIT:-80000}"
CONCURRENCY="${CONCURRENCY:-64}"
BACKBONE="${BACKBONE:-microsoft/mdeberta-v3-base}"
OUT_TAG="${OUT_TAG:-}"

export VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:---quantization fp8}"

TAG_SUFFIX=""
if [[ -n "$OUT_TAG" ]]; then
  TAG_SUFFIX="_${OUT_TAG}"
fi
JUDGED_FILE="${JUDGED_FILE:-$BEEGFS_ROOT/phase0b/scorer/judged_${JUDGE_LIMIT}${TAG_SUFFIX}.jsonl}"
SCORER_DIR="${SCORER_DIR:-$BEEGFS_ROOT/phase0b/scorer/scorer${TAG_SUFFIX}}"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill -TERM "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$NVME_SCRATCH"
}
trap cleanup EXIT USR1

if [[ "$MODE" == "judge" ]]; then
  if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    start_vllm_server "$JUDGE_MODEL" "127.0.0.1" "$PORT" "$TP_SIZE" "$MAX_MODEL_LEN"
    wait_for_vllm_health "$PORT" "$VLLM_PID"
  fi

  python -m runa.data.quality_scorer judge \
    --input "$IN_PATH" \
    --output "$JUDGED_FILE" \
    --endpoint "http://127.0.0.1:${PORT}/v1" \
    --model "$JUDGE_MODEL" \
    --concurrency "$CONCURRENCY" \
    --limit "$JUDGE_LIMIT"
elif [[ "$MODE" == "train" ]]; then
  TRAIN_IN="${2:-$JUDGED_FILE}"
  python -m runa.data.quality_scorer train \
    --input "$TRAIN_IN" \
    --output-dir "$SCORER_DIR" \
    --backbone "$BACKBONE"
else
  python -m runa.data.quality_scorer score \
    --input "$IN_PATH" \
    --model-dir "$SCORER_DIR" \
    --out-mid "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid${TAG_SUFFIX}.jsonl" \
    --out-hq "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_hq${TAG_SUFFIX}.jsonl"
fi
