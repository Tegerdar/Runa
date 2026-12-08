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

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/scorer" "$BEEGFS_ROOT/phase0b/lv_scored"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

MODE="${1:-score}"  # judge | train | score
IN_PATH="${2:-$BEEGFS_ROOT/phase0b/lv_clean}"
JUDGE_MODEL="${3:-Qwen/Qwen4-35B-A3B-FP8}"
PORT="${4:-8000}"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill -TERM "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT USR1

if [[ "$MODE" == "judge" ]]; then
  if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    vllm serve "$JUDGE_MODEL" \
      --host 127.0.0.1 \
      --port "$PORT" \
      --tensor-parallel-size 2 \
      --gpu-memory-utilization 0.92 &
    VLLM_PID=$!
    for _ in $(seq 1 120); do
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
        break
      fi
      sleep 2
    done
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
