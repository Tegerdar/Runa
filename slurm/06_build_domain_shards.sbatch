#!/usr/bin/env bash
#SBATCH --job-name=runa_build_shards
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$NVME_SCRATCH/shards_tmp" "$BEEGFS_ROOT/phase0b/shards"
trap 'rm -rf "$NVME_SCRATCH"' EXIT

DOMAIN="$1"
shift

python -m runa.data.build_domain_shards \
  --domain "$DOMAIN" \
  --inputs "$@" \
  --tokenizer "$REPO_ROOT/data/tokenizer/runa_49k.json" \
  --output-dir "$NVME_SCRATCH/shards_tmp"

rsync -a "$NVME_SCRATCH/shards_tmp/$DOMAIN" "$BEEGFS_ROOT/phase0b/shards/"
if [[ -d "$NVME_SCRATCH/shards_tmp/val" ]]; then
  rsync -a "$NVME_SCRATCH/shards_tmp/val" "$BEEGFS_ROOT/phase0b/shards/"
fi
