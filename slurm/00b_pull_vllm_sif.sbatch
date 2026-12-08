#!/usr/bin/env bash
#SBATCH --job-name=runa_pull_vllm_sif
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/cluster.env"
mkdir -p logs "$BEEGFS_ROOT/containers" "$NVME_SCRATCH/sing_cache" "$NVME_SCRATCH/sing_tmp"
trap 'rm -rf "$NVME_SCRATCH"' EXIT

if ! command -v singularity >/dev/null 2>&1; then
  module load "${SINGULARITY_MODULE:-singularity/3.11.4}"
fi

export SINGULARITY_CACHEDIR="$NVME_SCRATCH/sing_cache"
export SINGULARITY_TMPDIR="$NVME_SCRATCH/sing_tmp"
export APPTAINER_CACHEDIR="$NVME_SCRATCH/sing_cache"
export APPTAINER_TMPDIR="$NVME_SCRATCH/sing_tmp"

IMAGE_URI="${1:-docker://vllm/vllm-openai:latest}"
IMAGE_BASENAME="${IMAGE_URI##*/}"
IMAGE_BASENAME="${IMAGE_BASENAME//:/_}.sif"
OUT_SIF="${2:-$BEEGFS_ROOT/containers/$IMAGE_BASENAME}"
TMP_SIF="$NVME_SCRATCH/image.sif"

echo "Pulling $IMAGE_URI -> $OUT_SIF"
singularity pull --force "$TMP_SIF" "$IMAGE_URI"
cp -f "$TMP_SIF" "${OUT_SIF}.tmp"
mv -f "${OUT_SIF}.tmp" "$OUT_SIF"
ls -lh "$OUT_SIF"
