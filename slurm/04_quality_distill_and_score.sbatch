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
}
trap cleanup EXIT USR1

if [[ "$MODE" == "judge" ]]; then
  if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    VLLM_ARGS=(
      "$JUDGE_MODEL"
      --host 127.0.0.1
      --port "$PORT"
      --tensor-parallel-size 2
      --gpu-memory-utilization 0.92
      --max-model-len "$MAX_MODEL_LEN"
      --trust-remote-code
      --disable-custom-all-reduce
    )
    case "${JUDGE_MODEL,,}" in
      *gemma-4*) VLLM_ARGS+=(--reasoning-parser gemma4) ;;
      *qwen4*) VLLM_ARGS+=(--reasoning-parser qwen4) ;;
    esac
    if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
      read -r -a _EXTRA_ARR <<< "$VLLM_EXTRA_ARGS"
      VLLM_ARGS+=("${_EXTRA_ARR[@]}")
    fi

    vllm serve "${VLLM_ARGS[@]}" &
    VLLM_PID=$!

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
