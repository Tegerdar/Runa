#!/usr/bin/env bash
#SBATCH --job-name=runa_synth_lv
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --array=0-2
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%A_%a.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/lv_synth"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

RECIPE="${1:-lv_synth_textbook}"
IN_PATH="${2:-$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid.jsonl}"
MODEL="${3:-Qwen/Qwen4-35B-A3B-FP8}"
EFFORT="${4:-low}"
NUM_WORKERS="${SLURM_ARRAY_TASK_COUNT:-3}"
WORKER_ID="${SLURM_ARRAY_TASK_ID:-0}"
PORT=$((8000 + WORKER_ID))
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

VLLM_ARGS=(
  "$MODEL"
  --host 127.0.0.1
  --port "$PORT"
  --tensor-parallel-size 2
  --gpu-memory-utilization 0.92
  --max-model-len "$MAX_MODEL_LEN"
  --trust-remote-code
  --disable-custom-all-reduce
)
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
trap 'kill -TERM "$VLLM_PID" 2>/dev/null || true' EXIT USR1

READY=0
for _ in $(seq 1 450); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited before becoming healthy." >&2
    exit 1
  fi
  sleep 2
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: Timed out waiting for vLLM /health on port ${PORT}." >&2
  exit 1
fi

GEN_ARGS=(
  --input "$IN_PATH"
  --output "$BEEGFS_ROOT/phase0b/lv_synth/${RECIPE}_w${WORKER_ID}.jsonl"
  --recipe "$RECIPE"
  --endpoint "http://127.0.0.1:${PORT}/v1"
  --model "$MODEL"
  --worker-id "$WORKER_ID"
  --num-workers "$NUM_WORKERS"
)
if [[ -n "$EFFORT" && "$EFFORT" != "none" ]]; then
  GEN_ARGS+=(--reasoning-effort "$EFFORT")
fi

python -m runa.data.synthetic_lv generate "${GEN_ARGS[@]}"
