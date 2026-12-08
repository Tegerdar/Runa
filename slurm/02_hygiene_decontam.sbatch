#!/usr/bin/env bash
#SBATCH --job-name=runa_hygiene_decontam
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/slurm-%x-%A_%a.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$NVME_SCRATCH/hygiene" "$BEEGFS_ROOT/phase0b/lv_clean"
trap 'rm -rf "$NVME_SCRATCH"' EXIT

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
NUM_WORKERS="${SLURM_ARRAY_TASK_COUNT:-8}"
IN_PATH="${1:-$BEEGFS_ROOT/phase0b/lv_dedup}"
HYG_FILE="$NVME_SCRATCH/hygiene/hyg_${TASK_ID}.jsonl"
OUT_FILE="$BEEGFS_ROOT/phase0b/lv_clean/clean_${TASK_ID}.jsonl"
REF_HOLD_OUT="$REPO_ROOT/data/tokenizer/runa_49k_val_holdout.jsonl"

python -m runa.data.hygiene \
  --input "$IN_PATH" \
  --output "$HYG_FILE" \
  --worker-id "$TASK_ID" \
  --num-workers "$NUM_WORKERS"

DECONTAM_ARGS=(
  --input "$HYG_FILE"
  --output "$OUT_FILE"
  --hf-benchmarks "facebook/belebele:lvs_Latn:test" "openlanguagedata/flores_plus:lvs_Latn:devtest"
)
if [[ -f "$REF_HOLD_OUT" ]]; then
  DECONTAM_ARGS+=(--ref-jsonl "$REF_HOLD_OUT")
fi

python -m runa.data.decontaminate "${DECONTAM_ARGS[@]}"
