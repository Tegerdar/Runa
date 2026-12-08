#!/usr/bin/env bash
#SBATCH --job-name=runa_quality_scorer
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
mkdir -p logs "$BEEGFS_ROOT/phase0b/scorer" "$BEEGFS_ROOT/phase0b/lv_scored" "$NVME_SCRATCH"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

MODE="${1:-score}"  # judge | train | score
IN_PATH="${2:-$BEEGFS_ROOT/phase0b/lv_clean}"
JUDGE_MODEL="${3:-Qwen/Qwen4-35B-A3B-FP8}"
PORT="${4:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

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
    start_vllm_server "$JUDGE_MODEL" "127.0.0.1" "$PORT" 2 "$MAX_MODEL_LEN"
    wait_for_vllm_health "$PORT" "$VLLM_PID"
  fi

  python -m runa.data.quality_scorer judge \
    --input "$IN_PATH" \
    --output "$BEEGFS_ROOT/phase0b/scorer/judged_80k.jsonl" \
    --endpoint "http://127.0.0.1:${PORT}/v1" \
    --model "$JUDGE_MODEL" \
    --limit 80000
elif [[ "$MODE" == "train" ]]; then
  python -m runa.data.quality_scorer train \
    --input "$BEEGFS_ROOT/phase0b/scorer/judged_80k.jsonl" \
    --output-dir "$BEEGFS_ROOT/phase0b/scorer/mdeberta_lv_scorer"
else
  python -m runa.data.quality_scorer score \
    --input "$IN_PATH" \
    --model-dir "$BEEGFS_ROOT/phase0b/scorer/mdeberta_lv_scorer" \
    --out-mid "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid.jsonl" \
    --out-hq "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_hq.jsonl"
fi
