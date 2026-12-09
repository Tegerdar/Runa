#!/usr/bin/env bash
# Shared vLLM launcher supporting both bare .venv and Singularity (.sif) containers.

start_vllm_server() {
  local model="$1"
  local host="$2"
  local port="$3"
  local tp_size="$4"
  local max_model_len="$5"

  local -a vllm_args=(
    "$model"
    --host "$host"
    --port "$port"
    --tensor-parallel-size "$tp_size"
    --gpu-memory-utilization 0.92
    --max-model-len "$max_model_len"
    --enable-prefix-caching
    --trust-remote-code
  )
  if [[ "$tp_size" -gt 1 ]]; then
    vllm_args+=(--disable-custom-all-reduce)
  fi
  case "${model,,}" in
    *gemma-4*) vllm_args+=(--reasoning-parser gemma4) ;;
    *qwen4*) vllm_args+=(--reasoning-parser qwen4) ;;
  esac
  if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    local -a extra_arr=()
    read -r -a extra_arr <<< "$VLLM_EXTRA_ARGS"
    vllm_args+=("${extra_arr[@]}")
  fi

  if [[ -n "${VLLM_SIF:-}" ]]; then
    if [[ ! -f "$VLLM_SIF" ]]; then
      echo "ERROR: VLLM_SIF not found: $VLLM_SIF" >&2
      return 1
    fi
    if ! command -v singularity >/dev/null 2>&1; then
      module load "${SINGULARITY_MODULE:-singularity/3.11.4}"
    fi
    mkdir -p "$HF_HOME" "$NVME_SCRATCH/vllm_cache" "$NVME_SCRATCH/triton_cache" "$NVME_SCRATCH/inductor_cache"

    local -a sing_args=(
      exec --nv --cleanenv
      --bind "$HF_HOME:$HF_HOME"
      --bind "$NVME_SCRATCH:$NVME_SCRATCH"
      --env "HF_HOME=$HF_HOME"
      --env "TMPDIR=$NVME_SCRATCH"
      --env "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}"
      --env "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}"
      --env "XDG_CACHE_HOME=$NVME_SCRATCH/vllm_cache"
      --env "VLLM_CACHE_ROOT=$NVME_SCRATCH/vllm_cache"
      --env "TRITON_CACHE_DIR=$NVME_SCRATCH/triton_cache"
      --env "TORCHINDUCTOR_CACHE_DIR=$NVME_SCRATCH/inductor_cache"
    )
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
      sing_args+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    fi
    if [[ -n "${HF_TOKEN:-}" ]]; then
      sing_args+=(--env "HF_TOKEN=$HF_TOKEN")
    fi
    if [[ "${model,,}" == *qwen4* ]]; then
      sing_args+=(--env "VLLM_USE_RUST_FRONTEND=1")
    fi

    singularity "${sing_args[@]}" "$VLLM_SIF" vllm serve "${vllm_args[@]}" &
    VLLM_PID=$!
  else
    if [[ "${model,,}" == *qwen4* ]]; then
      export VLLM_USE_RUST_FRONTEND=1
    fi
    vllm serve "${vllm_args[@]}" &
    VLLM_PID=$!
  fi
}

wait_for_vllm_health() {
  local port="$1"
  local vllm_pid="$2"
  local max_iters="${3:-450}"
  local ready=0

  for _ in $(seq 1 "$max_iters"); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "$vllm_pid" 2>/dev/null; then
      echo "ERROR: vLLM exited before becoming healthy." >&2
      return 1
    fi
    sleep 2
  done

  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: Timed out waiting for vLLM /health on port ${port}." >&2
    return 1
  fi
}
