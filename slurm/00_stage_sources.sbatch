#!/usr/bin/env bash
#SBATCH --job-name=runa_stage_sources
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/phase0b/raw"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

python -m runa.data.stage_sources \
  --config "$REPO_ROOT/configs/phase0b_pipeline.yaml" \
  --output-dir "$BEEGFS_ROOT/phase0b/raw" \
  "$@"
