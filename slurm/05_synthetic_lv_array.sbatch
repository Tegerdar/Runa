#!/usr/bin/env bash
#SBATCH --job-name=runa_synth_lv
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-7
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%A_%a.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/lv_synth"

RECIPE="${1:-lv_synth_textbook}"
IN_JSONL="${2:-$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid.jsonl}"
MODEL="${3:-Qwen/Qwen4-35B-A3B-FP8}"
EFFORT="${4:-low}"
NUM_WORKERS="${SLURM_ARRAY_TASK_COUNT:-8}"
WORKER_ID="${SLURM_ARRAY_TASK_ID:-0}"
PORT=$((8000 + WORKER_ID))

vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 2 --gpu-memory-utilization 0.92 &
VLLM_PID=$!
trap 'kill -TERM "$VLLM_PID" 2>/dev/null || true' EXIT USR1

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    break
  fi
  sleep 2
done

python -m runa.data.synthetic_lv generate \
  --input "$IN_JSONL" \
  --output "$BEEGFS_ROOT/phase0b/lv_synth/${RECIPE}_w${WORKER_ID}.jsonl" \
  --recipe "$RECIPE" \
  --endpoint "http://127.0.0.1:${PORT}/v1" \
  --model "$MODEL" \
  --reasoning-effort "$EFFORT" \
  --worker-id "$WORKER_ID" \
  --num-workers "$NUM_WORKERS"
