#!/usr/bin/env bash
#SBATCH --job-name=runa_dedup_lv
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$NVME_SCRATCH/dedup_work" "$BEEGFS_ROOT/phase0b/lv_dedup"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

python -m runa.data.dedup_datatrove \
  --config "$REPO_ROOT/configs/phase0b_pipeline.yaml" \
  --inputs "$@" \
  --work-dir "$NVME_SCRATCH/dedup_work" \
  --output-dir "$BEEGFS_ROOT/phase0b/lv_dedup" \
  --executor slurm \
  --partition "$SLURM_PARTITION_CPU"
