#!/usr/bin/env bash
#SBATCH --job-name=runa_hygiene_decontam
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/slurm-%x-%A_%a.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$NVME_SCRATCH/hygiene" "$BEEGFS_ROOT/phase0b/lv_clean"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
IN_FILE="$BEEGFS_ROOT/phase0b/lv_dedup/part_${TASK_ID}.jsonl"
HYG_FILE="$NVME_SCRATCH/hygiene/hyg_${TASK_ID}.jsonl"
OUT_FILE="$BEEGFS_ROOT/phase0b/lv_clean/clean_${TASK_ID}.jsonl"

python -m runa.data.hygiene --input "$IN_FILE" --output "$HYG_FILE"

python -m runa.data.decontaminate \
  --input "$HYG_FILE" \
  --output "$OUT_FILE" \
  --ref-jsonl "$BEEGFS_ROOT/phase0b/val_holdout.jsonl" \
  --hf-benchmarks "facebook/belebele:lvs_Latn:test" "openlanguagedata/flores_plus:lvs_Latn:devtest"
