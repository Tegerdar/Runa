"""Problem 1 scaling and cluster benchmarks (EXP-005a data/fleet + EXP-005b GPU/fabric)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "FleetProfile": ("runa.bench.bench_problem1_data", "FleetProfile"),
    "L40S_BF16_TFLOPS": ("runa.bench.bench_problem1_gpu", "L40S_BF16_TFLOPS"),
    "L40S_FP8_TFLOPS": ("runa.bench.bench_problem1_gpu", "L40S_FP8_TFLOPS"),
    "MODEL_PRESETS": ("runa.bench.bench_problem1_gpu", "MODEL_PRESETS"),
    "MUENNIGHOFF_R_D_STAR": ("runa.bench.bench_problem1_data", "MUENNIGHOFF_R_D_STAR"),
    "ModelSpec": ("runa.bench.bench_problem1_gpu", "ModelSpec"),
    "Problem1Config": ("runa.bench.bench_problem1_data", "Problem1Config"),
    "SupplyScenario": ("runa.bench.bench_problem1_data", "SupplyScenario"),
    "compute_mfu": ("runa.bench.bench_problem1_gpu", "compute_mfu"),
    "effective_tokens": ("runa.bench.bench_problem1_data", "effective_tokens"),
    "partition_indices": ("runa.bench.bench_problem1_gpu", "partition_indices"),
    "run_problem1_data_benchmark": (
        "runa.bench.bench_problem1_data",
        "run_problem1_data_benchmark",
    ),
}

__all__ = [
    "L40S_BF16_TFLOPS",
    "L40S_FP8_TFLOPS",
    "MODEL_PRESETS",
    "MUENNIGHOFF_R_D_STAR",
    "FleetProfile",
    "ModelSpec",
    "Problem1Config",
    "SupplyScenario",
    "compute_mfu",
    "effective_tokens",
    "partition_indices",
    "run_problem1_data_benchmark",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    return getattr(import_module(mod_name), attr_name)
