#!/usr/bin/env bash
#SBATCH --job-name=runa_dedup_lv
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=23:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$NVME_SCRATCH/dedup_work" "$BEEGFS_ROOT/phase0b/lv_dedup"
trap 'rm -rf "$NVME_SCRATCH"' EXIT

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi

if [[ $# -eq 0 ]]; then
  INPUTS=("$BEEGFS_ROOT/phase0b/raw/latvian_web")
else
  INPUTS=("$@")
fi

python -m runa.data.dedup_datatrove \
  --config "$REPO_ROOT/configs/phase0b_pipeline.yaml" \
  --inputs "${INPUTS[@]}" \
  --work-dir "$NVME_SCRATCH/dedup_work" \
  --output-dir "$BEEGFS_ROOT/phase0b/lv_dedup" \
  --executor local \
  --tasks "${SLURM_CPUS_PER_TASK:-32}" \
  --workers "${SLURM_CPUS_PER_TASK:-32}"
