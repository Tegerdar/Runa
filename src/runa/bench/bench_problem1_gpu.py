"""EXP-005b: Multi-node L40S GPU & admin fabric benchmark suite for Problem 1."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import socket
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

L40S_BF16_TFLOPS = 362.0
L40S_FP8_TFLOPS = 733.0

BENCH_MODES: tuple[str, ...] = (
    "fabric_audit",
    "fsdp2_bf16",
    "hsdp_gradaccum_fp8",
    "diloco_ddp_fp8",
    "diloco_hsdp_fp8",
    "streaming_diloco_ddp_fp8",
)


@dataclass(frozen=True)
class ModelSpec:
    """Runa-shaped Dense Transformer specification for GPU benchmarking."""

    name: str
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int = 49_152
    tied_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def estimate_active_params(self) -> int:
        """Return exact trainable parameter count for this Transformer spec."""
        kv_dim = self.n_kv_heads * self.head_dim
        emb_params = self.vocab_size * self.d_model
        lm_head_params = 0 if self.tied_embeddings else emb_params
        per_layer_attn = (
            self.d_model * self.d_model
            + 2 * (self.d_model * kv_dim)
            + self.d_model * self.d_model
            + 2 * self.head_dim
        )
        per_layer_mlp = 3 * self.d_model * self.d_ff
        per_layer_norms = 2 * self.d_model
        return (
            emb_params
            + lm_head_params
            + self.n_layers * (per_layer_attn + per_layer_mlp + per_layer_norms)
            + self.d_model
        )


MODEL_PRESETS: dict[str, ModelSpec] = {
    "300m": ModelSpec(
        name="300m",
        d_model=1024,
        n_layers=18,
        n_heads=16,
        n_kv_heads=4,
        d_ff=2816,
        vocab_size=49_152,
        tied_embeddings=False,
    ),
    "1b": ModelSpec(
        name="1b",
        d_model=2048,
        n_layers=18,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        vocab_size=49_152,
        tied_embeddings=False,
    ),
}


def step_flops(active_params: int, batch_tokens: int) -> float:
    """Standard `6 * N * D` forward+backward FLOP estimate."""
    return 6.0 * float(active_params) * float(batch_tokens)


def compute_mfu(
    tokens_per_sec_per_gpu: float,
    active_params: int,
    peak_tflops: float,
) -> float:
    """Compute Model FLOPs Utilization (%) from per-GPU throughput."""
    if tokens_per_sec_per_gpu <= 0.0 or active_params <= 0 or peak_tflops <= 0.0:
        return 0.0
    achieved_flops = step_flops(active_params, 1) * tokens_per_sec_per_gpu
    return (achieved_flops / (peak_tflops * 1e12)) * 100.0


def partition_indices(total: int, num_fragments: int) -> list[tuple[int, int]]:
    """Partition `total` items into `min(total, num_fragments)` contiguous `[start, end)` slices."""
    if total <= 0:
        return []
    k = max(1, min(total, num_fragments))
    base, rem = divmod(total, k)
    slices: list[tuple[int, int]] = []
    start = 0
    for idx in range(k):
        end = start + base + (1 if idx < rem else 0)
        slices.append((start, end))
        start = end
    return slices


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for EXP-005b GPU and fabric benchmarks."""
    parser = argparse.ArgumentParser(description="EXP-005b L40S multi-node GPU & fabric benchmark.")
    parser.add_argument("--mode", choices=BENCH_MODES, required=True)
    parser.add_argument("--model-preset", choices=tuple(MODEL_PRESETS), default="1b")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--diloco-inner-steps", type=int, default=10)
    parser.add_argument("--diloco-outer-lr", type=float, default=0.7)
    parser.add_argument("--diloco-nesterov-momentum", type=float, default=0.9)
    parser.add_argument("--streaming-fragments", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--fp8", action="store_true", default=False)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp8"), default="auto")
    parser.add_argument("--nccl-timeout-sec", type=int, default=0)
    parser.add_argument("--sizes-mb", nargs="+", type=int, default=[1, 4, 16, 64, 256, 512])
    parser.add_argument("--output-json", default="")
    parser.add_argument("--run-tag", default="")
    return parser.parse_args(argv)


def _run_diag_cmd(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        return f"unavailable ({cmd[0]} not found)"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        out = (proc.stdout or proc.stderr or "").strip()
        return out[:4000] if out else f"exit={proc.returncode} (empty)"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"error: {exc}"


def _collect_nccl_env() -> dict[str, str]:
    keys = (
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_BUFFSIZE",
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "CUDA_VISIBLE_DEVICES",
    )
    return {k: os.environ.get(k, "") for k in keys if k in os.environ}


def _discover_topology(dist: Any, rank: int, world_size: int) -> dict[str, Any]:
    node_id = os.environ.get("SLURM_NODEID") or socket.gethostname()
    node_ids: list[str] = [""] * world_size
    dist.all_gather_object(node_ids, str(node_id))

    ranks_by_node: dict[str, list[int]] = defaultdict(list)
    for r, nid in enumerate(node_ids):
        ranks_by_node[nid].append(r)
    ordered_nodes = sorted(ranks_by_node)
    my_node = str(node_id)
    my_node_ranks = sorted(ranks_by_node[my_node])
    leaders = [min(ranks_by_node[n]) for n in ordered_nodes]

    node_groups = {n: dist.new_group(ranks=sorted(ranks_by_node[n])) for n in ordered_nodes}
    outer_group = dist.new_group(ranks=leaders) if len(leaders) > 1 else None
    is_homogeneous = len({len(v) for v in ranks_by_node.values()}) == 1

    return {
        "node_ids": ordered_nodes,
        "ranks_by_node": {k: sorted(v) for k, v in ranks_by_node.items()},
        "my_node": my_node,
        "my_node_ranks": my_node_ranks,
        "my_node_group": node_groups[my_node],
        "leaders": leaders,
        "is_leader": rank == my_node_ranks[0],
        "outer_group": outer_group,
        "is_homogeneous": is_homogeneous,
    }


def _run_fabric_audit(
    args: argparse.Namespace,
    torch: Any,
    dist: Any,
    rank: int,
    world_size: int,
    topo: dict[str, Any],
) -> dict[str, Any]:
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
    results: list[dict[str, Any]] = []

    for size_mb in args.sizes_mb:
        num_elems = (size_mb * 1024 * 1024) // 2  # bf16 = 2 bytes
        for op in ("all_reduce", "all_gather", "reduce_scatter"):
            if op == "all_reduce":
                buf = torch.ones(num_elems, dtype=torch.bfloat16, device=device)

                def _run_op(tensor: Any = buf) -> None:
                    dist.all_reduce(tensor)

                factor = 2.0 * (world_size - 1) / world_size
            elif op == "all_gather":
                chunk = max(1, num_elems // world_size)
                inp = torch.ones(chunk, dtype=torch.bfloat16, device=device)
                out = torch.empty(chunk * world_size, dtype=torch.bfloat16, device=device)

                def _run_op(out_t: Any = out, in_t: Any = inp) -> None:
                    dist.all_gather_into_tensor(out_t, in_t)

                factor = (world_size - 1) / world_size
            else:
                chunk = max(1, num_elems // world_size)
                inp = torch.ones(chunk * world_size, dtype=torch.bfloat16, device=device)
                out = torch.empty(chunk, dtype=torch.bfloat16, device=device)

                def _run_op(out_t: Any = out, in_t: Any = inp) -> None:
                    dist.reduce_scatter_tensor(out_t, in_t)

                factor = (world_size - 1) / world_size

            for _ in range(3):
                _run_op()
            torch.cuda.synchronize()
            dist.barrier()

            t0 = time.perf_counter()
            iters = 10
            for _ in range(iters):
                _run_op()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) / iters

            payload_gb = (size_mb * 1024 * 1024) / 1e9
            algbw = payload_gb / elapsed if elapsed > 0 else 0.0
            busbw = algbw * factor
            results.append(
                {
                    "op": op,
                    "size_mb": size_mb,
                    "latency_ms": round(elapsed * 1000.0, 3),
                    "algbw_gbps": round(algbw, 3),
                    "busbw_gbps": round(busbw, 3),
                }
            )

    diagnostics: dict[str, str] = {}
    if topo["is_leader"]:
        diagnostics = {
            "hostname": socket.gethostname(),
            "nvidia_smi_topo": _run_diag_cmd(["nvidia-smi", "topo", "-m"]),
            "pci_acs_check": _run_diag_cmd(["bash", "-lc", "lspci -vvv | grep -i -E 'ACSCtl|LnkSta:' | head -n 40"]),
            "ip_link": _run_diag_cmd(["ip", "-br", "link"]),
            "ibv_devinfo": _run_diag_cmd(["ibv_devinfo"]),
        }

    return {
        "mode": "fabric_audit",
        "run_tag": args.run_tag,
        "world_size": world_size,
        "num_nodes": len(topo["node_ids"]),
        "ranks_by_node": topo["ranks_by_node"],
        "nccl_env": _collect_nccl_env(),
        "collectives": results,
        "diagnostics": diagnostics if rank == 0 else {},
    }


def _build_bench_transformer(spec: ModelSpec, torch: Any) -> Any:
    """Construct a minimal Runa-shaped Dense Transformer (RMSNorm, RoPE, QK-Norm, GQA, SwiGLU)."""
    nn = torch.nn
    F = torch.nn.functional

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: Any) -> Any:
            norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return norm * self.weight

    class GQA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = spec.n_heads
            self.n_kv_heads = spec.n_kv_heads
            self.head_dim = spec.head_dim
            self.q_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
            self.k_proj = nn.Linear(spec.d_model, spec.n_kv_heads * spec.head_dim, bias=False)
            self.v_proj = nn.Linear(spec.d_model, spec.n_kv_heads * spec.head_dim, bias=False)
            self.o_proj = nn.Linear(spec.d_model, spec.d_model, bias=False)
            self.q_norm = RMSNorm(spec.head_dim)
            self.k_norm = RMSNorm(spec.head_dim)

        def forward(self, x: Any, cos: Any, sin: Any) -> Any:
            bsz, seqlen, _ = x.shape
            q = self.q_norm(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim))
            k = self.k_norm(self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim))
            v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            q = torch.cat((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1)
            k = torch.cat((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1)

            repeat_factor = self.n_heads // self.n_kv_heads
            if repeat_factor > 1:
                k = k.repeat_interleave(repeat_factor, dim=1)
                v = v.repeat_interleave(repeat_factor, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, spec.d_model))

    class SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(spec.d_model, spec.d_ff, bias=False)
            self.up_proj = nn.Linear(spec.d_model, spec.d_ff, bias=False)
            self.down_proj = nn.Linear(spec.d_ff, spec.d_model, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn_norm = RMSNorm(spec.d_model)
            self.attn = GQA()
            self.mlp_norm = RMSNorm(spec.d_model)
            self.mlp = SwiGLU()

        def forward(self, x: Any, cos: Any, sin: Any) -> Any:
            x = x + self.attn(self.attn_norm(x), cos, sin)
            x = x + self.mlp(self.mlp_norm(x))
            return x

    class RunaBenchLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
            self.blocks = nn.ModuleList([Block() for _ in range(spec.n_layers)])
            self.norm = RMSNorm(spec.d_model)
            self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

        def forward(self, input_ids: Any, targets: Any) -> Any:
            _, seqlen = input_ids.shape
            half = spec.head_dim // 2
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, half, device=input_ids.device).float() / half)
            )
            pos = torch.arange(seqlen, device=input_ids.device).float()
            freqs = torch.outer(pos, inv_freq)
            cos = freqs.cos().to(torch.bfloat16)[None, None, :, :]
            sin = freqs.sin().to(torch.bfloat16)[None, None, :, :]

            x = self.tok_emb(input_ids)
            for blk in self.blocks:
                x = blk(x, cos, sin)
            logits = self.lm_head(self.norm(x))
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    return RunaBenchLM()


def _local_tensor(tensor: Any) -> Any:
    """Return local shard tensor if `tensor` is a PyTorch DTensor."""
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _maybe_enable_fp8(
    model: Any,
    use_fp8: bool,
    enable_fsdp_all_gather: bool,
    rank: int,
) -> tuple[bool, str]:
    if not use_fp8:
        return False, "bf16"
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        if rank == 0:
            print(f"[warn] torchao not available ({exc}); falling back to bf16.")
        return False, "bf16_fallback_no_torchao"

    def _module_filter(mod: Any, fqn: str) -> bool:
        return "lm_head" not in fqn

    cfg = Float8LinearConfig(enable_fsdp_float8_all_gather=enable_fsdp_all_gather)
    convert_to_float8_training(model, config=cfg, module_filter_fn=_module_filter)
    return True, "fp8"


def _run_training_bench(
    args: argparse.Namespace,
    torch: Any,
    dist: Any,
    rank: int,
    world_size: int,
    topo: dict[str, Any],
) -> dict[str, Any]:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.nn.parallel import DistributedDataParallel as DDP

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}")
    spec = MODEL_PRESETS[args.model_preset]
    model = _build_bench_transformer(spec, torch).to(device=device, dtype=torch.bfloat16)

    if args.fp8 or args.precision == "fp8":
        want_fp8 = True
    elif args.precision == "bf16":
        want_fp8 = False
    else:
        want_fp8 = args.mode != "fsdp2_bf16"
    is_hsdp_like = args.mode in ("hsdp_gradaccum_fp8", "diloco_hsdp_fp8")
    fp8_active, prec_label = _maybe_enable_fp8(
        model,
        use_fp8=want_fp8,
        enable_fsdp_all_gather=is_hsdp_like or args.mode == "fsdp2_bf16",
        rank=rank,
    )

    if args.mode == "fsdp2_bf16":
        for blk in model.blocks:
            fully_shard(blk)
        fully_shard(model)
        wrapped = model
    elif args.mode == "hsdp_gradaccum_fp8":
        if not topo["is_homogeneous"]:
            raise RuntimeError(
                f"hsdp_gradaccum_fp8 requires homogeneous node GPU counts; got {topo['ranks_by_node']}"
            )
        num_nodes = len(topo["node_ids"])
        local_sz = len(topo["my_node_ranks"])
        mesh = (
            init_device_mesh("cuda", (num_nodes, local_sz), mesh_dim_names=("dp_rep", "dp_shard"))
            if num_nodes > 1
            else init_device_mesh("cuda", (local_sz,), mesh_dim_names=("dp_shard",))
        )
        for blk in model.blocks:
            fully_shard(blk, mesh=mesh)
        fully_shard(model, mesh=mesh)
        wrapped = model
    elif args.mode in ("diloco_ddp_fp8", "streaming_diloco_ddp_fp8"):
        wrapped = (
            DDP(model, device_ids=[local_rank], process_group=topo["my_node_group"])
            if len(topo["my_node_ranks"]) > 1
            else model
        )
    elif args.mode == "diloco_hsdp_fp8":
        local_sz = len(topo["my_node_ranks"])
        if local_sz > 1:
            local_mesh = init_device_mesh(
                "cuda", (local_sz,), mesh_dim_names=("dp_shard",)
            )
            for blk in model.blocks:
                fully_shard(blk, mesh=local_mesh)
            fully_shard(model, mesh=local_mesh)
        wrapped = model
    else:
        raise ValueError(f"Unsupported training mode {args.mode!r}")

    if args.compile:
        wrapped = torch.compile(wrapped)

    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=3e-4, fused=True)

    # DiLoCo outer state (for diloco_* modes when num_nodes > 1)
    is_diloco = args.mode.startswith("diloco_") or args.mode.startswith("streaming_diloco_")
    params_list = [p for p in model.parameters() if p.requires_grad]
    anchor_params: list[Any] = []
    outer_velocity: list[Any] = []
    if is_diloco:
        anchor_params = [_local_tensor(p.detach()).clone() for p in params_list]
        outer_velocity = [torch.zeros_like(_local_tensor(p.detach())) for p in params_list]

    frag_slices = partition_indices(len(params_list), args.streaming_fragments)
    pending_handles: list[tuple[int, int, list[tuple[Any, Any]]]] = []

    tokens_per_micro = args.micro_batch * args.seq_len
    gen = torch.Generator(device=device).manual_seed(42 + rank)
    step_ms: list[float] = []
    comm_ms: list[float] = []
    losses: list[float] = []

    def _apply_diloco_outer(start: int, end: int) -> float:
        num_nodes = len(topo["node_ids"])
        if num_nodes <= 1 or topo["outer_group"] is None:
            return 0.0
        t_c0 = time.perf_counter()
        if topo["is_leader"]:
            deltas = [
                (anc - _local_tensor(p.data)).float()
                for p, anc in zip(params_list[start:end], anchor_params[start:end], strict=True)
            ]
            for d in deltas:
                dist.all_reduce(d, group=topo["outer_group"])
                d.div_(float(num_nodes))
            for p, anc, vel, d in zip(
                params_list[start:end],
                anchor_params[start:end],
                outer_velocity[start:end],
                deltas,
                strict=True,
            ):
                p_loc = _local_tensor(p.data)
                vel.mul_(args.diloco_nesterov_momentum).add_(d)
                update = d + args.diloco_nesterov_momentum * vel
                anc.data.sub_(update.to(anc.dtype), alpha=args.diloco_outer_lr)
                p_loc.copy_(anc.data)
        if len(topo["my_node_ranks"]) > 1:
            leader_rank = topo["my_node_ranks"][0]
            for p, anc in zip(params_list[start:end], anchor_params[start:end], strict=True):
                p_loc = _local_tensor(p.data)
                dist.broadcast(p_loc, src=leader_rank, group=topo["my_node_group"])
                anc.data.copy_(p_loc)
        torch.cuda.synchronize()
        return (time.perf_counter() - t_c0) * 1000.0

    def _drain_streaming_handles() -> float:
        if not pending_handles:
            return 0.0
        num_nodes = len(topo["node_ids"])
        t_c0 = time.perf_counter()
        while pending_handles:
            prev_s, prev_e, hlist = pending_handles.pop(0)
            if topo["is_leader"]:
                for handle, d in hlist:
                    handle.wait()
                    d.div_(float(num_nodes))
                for p, anc, vel, (_, d) in zip(
                    params_list[prev_s:prev_e],
                    anchor_params[prev_s:prev_e],
                    outer_velocity[prev_s:prev_e],
                    hlist,
                    strict=True,
                ):
                    p_loc = _local_tensor(p.data)
                    vel.mul_(args.diloco_nesterov_momentum).add_(d)
                    update = d + args.diloco_nesterov_momentum * vel
                    anc.data.sub_(update.to(anc.dtype), alpha=args.diloco_outer_lr)
                    p_loc.copy_(anc.data)
            if len(topo["my_node_ranks"]) > 1:
                leader_rank = topo["my_node_ranks"][0]
                for p, anc in zip(
                    params_list[prev_s:prev_e], anchor_params[prev_s:prev_e], strict=True
                ):
                    p_loc = _local_tensor(p.data)
                    dist.broadcast(p_loc, src=leader_rank, group=topo["my_node_group"])
                    anc.data.copy_(p_loc)
        torch.cuda.synchronize()
        return (time.perf_counter() - t_c0) * 1000.0

    torch.cuda.reset_peak_memory_stats(device)
    total_steps = args.warmup_steps + args.steps

    for step in range(total_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(args.grad_accum):
            input_ids = torch.randint(
                0, spec.vocab_size, (args.micro_batch, args.seq_len), device=device, generator=gen
            )
            targets = torch.roll(input_ids, shifts=-1, dims=1)
            is_last_micro = micro == args.grad_accum - 1

            if hasattr(wrapped, "no_sync") and not is_last_micro:
                with wrapped.no_sync():
                    loss = wrapped(input_ids, targets) / float(args.grad_accum)
                    loss.backward()
            elif hasattr(wrapped, "set_requires_gradient_sync"):
                wrapped.set_requires_gradient_sync(is_last_micro)
                loss = wrapped(input_ids, targets) / float(args.grad_accum)
                loss.backward()
            else:
                loss = wrapped(input_ids, targets) / float(args.grad_accum)
                loss.backward()
            step_loss += float(loss.detach())

        optimizer.step()

        c_ms = 0.0
        if args.mode.startswith("diloco_") and (step + 1) % args.diloco_inner_steps == 0:
            c_ms = _apply_diloco_outer(0, len(params_list))
        elif args.mode == "streaming_diloco_ddp_fp8" and frag_slices:
            num_nodes = len(topo["node_ids"])
            if num_nodes > 1 and topo["outer_group"] is not None:
                c_ms = _drain_streaming_handles()
                t_launch = time.perf_counter()
                frag_idx = step % len(frag_slices)
                f_start, f_end = frag_slices[frag_idx]
                if topo["is_leader"]:
                    launched: list[tuple[Any, Any]] = []
                    for p, anc in zip(
                        params_list[f_start:f_end], anchor_params[f_start:f_end], strict=True
                    ):
                        d = (anc - _local_tensor(p.data)).float()
                        h = dist.all_reduce(d, group=topo["outer_group"], async_op=True)
                        launched.append((h, d))
                    pending_handles.append((f_start, f_end, launched))
                else:
                    pending_handles.append((f_start, f_end, []))
                c_ms += (time.perf_counter() - t_launch) * 1000.0

        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step >= args.warmup_steps:
            step_ms.append(dt_ms)
            comm_ms.append(c_ms)
            losses.append(step_loss)

    _drain_streaming_handles()

    sorted_ms = sorted(step_ms)
    p50_ms = sorted_ms[len(sorted_ms) // 2]
    p95_ms = sorted_ms[min(len(sorted_ms) - 1, math.floor(0.95 * len(sorted_ms)))]
    mean_ms = sum(step_ms) / len(step_ms)
    mean_comm_ms = sum(comm_ms) / len(comm_ms)
    tokens_per_step_gpu = tokens_per_micro * args.grad_accum
    tps_gpu = tokens_per_step_gpu / (mean_ms / 1000.0)
    peak_tflops = L40S_FP8_TFLOPS if fp8_active else L40S_BF16_TFLOPS
    active_params = spec.estimate_active_params()

    return {
        "mode": args.mode,
        "run_tag": args.run_tag,
        "model_preset": spec.name,
        "active_params": active_params,
        "world_size": world_size,
        "num_nodes": len(topo["node_ids"]),
        "ranks_by_node": topo["ranks_by_node"],
        "is_homogeneous": topo["is_homogeneous"],
        "precision": prec_label,
        "compiled": bool(args.compile),
        "seq_len": args.seq_len,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "diloco_inner_steps": args.diloco_inner_steps if is_diloco else None,
        "streaming_fragments": (
            args.streaming_fragments if args.mode == "streaming_diloco_ddp_fp8" else None
        ),
        "step_ms_p50": round(p50_ms, 2),
        "step_ms_p95": round(p95_ms, 2),
        "comm_ms_mean": round(mean_comm_ms, 2),
        "comm_overhead_pct": round(100.0 * mean_comm_ms / mean_ms, 2) if mean_ms > 0 else 0.0,
        "tokens_per_sec_per_gpu": round(tps_gpu, 1),
        "tokens_per_sec_total": round(tps_gpu * world_size, 1),
        "mfu_pct": round(compute_mfu(tps_gpu, active_params, peak_tflops), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        "loss_first": round(losses[0], 4),
        "loss_last": round(losses[-1], 4),
        "nccl_env": _collect_nccl_env(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("EXP-005b GPU benchmark requires CUDA GPUs.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    timeout_sec = (
        args.nccl_timeout_sec
        if args.nccl_timeout_sec > 0
        else (90 if args.mode == "fabric_audit" else 300)
    )
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(seconds=timeout_sec),
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    succeeded = False
    try:
        topo = _discover_topology(dist, rank, world_size)
        if args.mode == "fabric_audit":
            record = _run_fabric_audit(args, torch, dist, rank, world_size, topo)
        else:
            record = _run_training_bench(args, torch, dist, rank, world_size, topo)
        succeeded = True
    finally:
        if succeeded:
            dist.barrier()
        dist.destroy_process_group()

    if rank == 0:
        line = json.dumps(record)
        print(line)
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix == ".jsonl":
                with out_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            else:
                out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
