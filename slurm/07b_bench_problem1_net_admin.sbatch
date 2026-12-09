#!/usr/bin/env bash
#SBATCH --job-name=runa_exp005b_fabric
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
module purge

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
source "$SUBMIT_DIR/slurm/cluster.env"
source "$VENV_PATH/bin/activate"
mkdir -p logs "$BEEGFS_ROOT/bench/exp005b"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
BASE_PORT=$((29600 + (SLURM_JOB_ID % 1000)))
GPUS_PER_NODE=$(echo "${SLURM_GPUS_ON_NODE:-2}" | grep -oE '[0-9]+' | head -n1)
PASS_IDX=0

run_fabric_pass() {
  local tag="$1"
  local p2p_disable="$2"
  local ib_disable="$3"
  local extra_buff="$4"
  PASS_IDX=$((PASS_IDX + 1))
  local port=$((BASE_PORT + PASS_IDX))
  local rdzv_id="${SLURM_JOB_ID}_${PASS_IDX}"
  local out_json="$BEEGFS_ROOT/bench/exp005b/fabric_audit_${tag}_${SLURM_JOB_ID}.json"

  echo "=== [EXP-005b Fabric Audit] tag=${tag} NCCL_P2P_DISABLE=${p2p_disable} NCCL_IB_DISABLE=${ib_disable} ==="
  if ! NCCL_P2P_DISABLE="$p2p_disable" \
       NCCL_IB_DISABLE="$ib_disable" \
       NCCL_BUFFSIZE="$extra_buff" \
       TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
       timeout 180 \
       srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 \
         torchrun \
           --nnodes="$SLURM_NNODES" \
           --nproc_per_node="$GPUS_PER_NODE" \
           --rdzv_backend=c10d \
           --rdzv_id="$rdzv_id" \
           --rdzv_endpoint="${MASTER_ADDR}:${port}" \
           -m runa.bench.bench_problem1_gpu \
           --mode fabric_audit \
           --nccl-timeout-sec 90 \
           --run-tag "$tag" \
           --output-json "$out_json"; then
    echo "WARNING: Fabric pass '${tag}' failed or timed out (likely blocked by BIOS/ACS/NIC config)."
  fi
}

# A: Current cluster defaults
run_fabric_pass "default_p2p1_ib1" 1 1 2097152

# B: Test intra-node PCIe P2P (checks if PCIe ACS blocks peer-to-peer DMA)
run_fabric_pass "test_p2p0_ib1" 0 1 2097152

# C: Test RDMA / RoCEv2 + enlarged ring buffer
run_fabric_pass "test_p2p0_ib0_roce" 0 0 4194304

echo "=== Completed EXP-005b Fabric Audit ==="
python - "$BEEGFS_ROOT/bench/exp005b" "$SLURM_JOB_ID" <<'PY'
import json
import sys
from pathlib import Path

bench_dir = Path(sys.argv[1])
job_id = sys.argv[2]
files = sorted(bench_dir.glob(f"fabric_audit_*_{job_id}.json"))
if not files:
    print("No fabric audit JSON files found.")
    sys.exit(0)

print("\n| Pass Tag | World | 256MB AR busbw | 512MB AR busbw | 256MB AG busbw | 256MB RS busbw |")
print("| :--- | ---: | ---: | ---: | ---: | ---: |")
for f in files:
    d = json.loads(f.read_text(encoding="utf-8"))
    by_key = {(c["op"], c["size_mb"]): c["busbw_gbps"] for c in d.get("collectives", [])}
    print(
        f"| `{d.get('run_tag', f.stem)}` | {d.get('world_size')} | "
        f"{by_key.get(('all_reduce', 256), '—')} GB/s | "
        f"{by_key.get(('all_reduce', 512), '—')} GB/s | "
        f"{by_key.get(('all_gather', 256), '—')} GB/s | "
        f"{by_key.get(('reduce_scatter', 256), '—')} GB/s |"
    )

first = json.loads(files[0].read_text(encoding="utf-8"))
diag = first.get("diagnostics", {})
if diag:
    print("\n--- nvidia-smi topo -m ---")
    print(diag.get("nvidia_smi_topo", ""))
    print("\n--- PCIe ACS / Link Status (head) ---")
    print(diag.get("pci_acs_check", ""))
    print("\n--- ibv_devinfo ---")
    print(diag.get("ibv_devinfo", ""))
PY
