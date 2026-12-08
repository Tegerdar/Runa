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

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/exp003"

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

vllm serve "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --gpu-memory-utilization 0.92 &
VLLM_PID=$!
trap 'kill -TERM "$VLLM_PID" 2>/dev/null || true' EXIT USR1

for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    break
  fi
  sleep 2
done

SAFE_MODEL="${MODEL//\//__}"
MODEL_SPEC="${MODEL}@http://127.0.0.1:${PORT}/v1"
if [[ -n "$EFFORT" && "$EFFORT" != "none" ]]; then
  MODEL_SPEC="${MODEL_SPEC}@${EFFORT}"
fi

python -m runa.data.synthetic_lv bakeoff \
  --input "$INPUT_PATH" \
  --output "$BEEGFS_ROOT/phase0b/exp003/${RECIPE}_${SAFE_MODEL}_${EFFORT}.jsonl" \
  --recipe "$RECIPE" \
  --models "$MODEL_SPEC" \
  --samples "$SAMPLES"
