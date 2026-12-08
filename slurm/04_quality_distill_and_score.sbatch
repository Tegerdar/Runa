#!/usr/bin/env bash
#SBATCH --job-name=runa_quality_scorer
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/scorer" "$BEEGFS_ROOT/phase0b/lv_scored"

MODE="${1:-score}"  # judge | train | score
IN_JSONL="${2:-$BEEGFS_ROOT/phase0b/lv_clean/all_clean.jsonl}"

if [[ "$MODE" == "judge" ]]; then
  python -m runa.data.quality_scorer judge \
    --input "$IN_JSONL" \
    --output "$BEEGFS_ROOT/phase0b/scorer/judged_80k.jsonl" \
    --endpoint "http://127.0.0.1:8000/v1" \
    --model "Qwen/Qwen4-35B-A3B-FP8" \
    --limit 80000
elif [[ "$MODE" == "train" ]]; then
  python -m runa.data.quality_scorer train \
    --input "$BEEGFS_ROOT/phase0b/scorer/judged_80k.jsonl" \
    --output-dir "$BEEGFS_ROOT/phase0b/scorer/mdeberta_lv_scorer"
else
  python -m runa.data.quality_scorer score \
    --input "$IN_JSONL" \
    --model-dir "$BEEGFS_ROOT/phase0b/scorer/mdeberta_lv_scorer" \
    --out-mid "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_mid.jsonl" \
    --out-hq "$BEEGFS_ROOT/phase0b/lv_scored/lv_web_hq.jsonl"
fi
