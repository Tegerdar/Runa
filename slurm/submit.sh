#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/cluster.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: $ENV_FILE not found. Copy slurm/cluster.env.example to slurm/cluster.env first." >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$ENV_FILE"

if [[ -z "${SLURM_ACCOUNT:-}" || "$SLURM_ACCOUNT" == "your_account" ]]; then
  echo "Error: Set SLURM_ACCOUNT in $ENV_FILE (check: sacctmgr show assoc user=\$USER)." >&2
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <sbatch_options...> <script.sbatch> [script_args...]" >&2
  exit 1
fi

mkdir -p logs
exec sbatch --account="$SLURM_ACCOUNT" "$@"
