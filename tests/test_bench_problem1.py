"""CPU unit tests for Problem 1 scaling & GPU benchmark harnesses (EXP-005a / EXP-005b)."""

from __future__ import annotations

import math

import pytest

from runa.bench.bench_problem1_data import (
    MUENNIGHOFF_R_D_STAR,
    effective_tokens,
    run_problem1_data_benchmark,
)
from runa.bench.bench_problem1_gpu import (
    L40S_BF16_TFLOPS,
    L40S_FP8_TFLOPS,
    MODEL_PRESETS,
    compute_mfu,
    parse_args,
    partition_indices,
    step_flops,
)


def test_muennighoff_effective_tokens_exact() -> None:
    assert effective_tokens(0.0, 1.0) == 0.0
    assert effective_tokens(1.0, 0.0) == 0.0
    assert effective_tokens(0.5, 1.0) == pytest.approx(0.5)
    assert effective_tokens(1.0, 1.0) == pytest.approx(1.0)

    # 4 epochs (R_D = 3 repeats): U * (1 + R* * (1 - exp(-3 / R*)))
    expected_4ep = 1.0 * (1.0 + MUENNIGHOFF_R_D_STAR * (1.0 - math.exp(-3.0 / MUENNIGHOFF_R_D_STAR)))
    assert effective_tokens(4.0, 1.0) == pytest.approx(expected_4ep)
    assert 3.6 < expected_4ep < 3.8

    # 25 epochs wastes most marginal draws compared to 4 epochs.
    eff_25ep = effective_tokens(25.0, 1.0)
    assert eff_25ep < 1.0 + MUENNIGHOFF_R_D_STAR
    assert eff_25ep / 25.0 < 0.55

    # Asymptote U * (1 + R_D*) as D -> inf
    assert effective_tokens(1e9, 2.0) == pytest.approx(2.0 * (1.0 + MUENNIGHOFF_R_D_STAR))


def test_problem1_data_benchmark_findings() -> None:
    report = run_problem1_data_benchmark()
    base_supply = {
        row["config_id"]: row for row in report["supply_results"] if row["scenario"] == "base"
    }

    baseline = base_supply["baseline_current_100b"]
    sol_1a = base_supply["sol_1a_diloco_100b"]
    sol_1b = base_supply["sol_1b_hsdp_sync_30b"]
    sol_1c_only = base_supply["sol_1c_fabric_uncapped_100b"]

    # Baseline and fabric-only suffer severe lv_web_hq epoch blowup (>15 epochs).
    assert baseline["max_real_lv_epoch"] > 15.0
    assert baseline["max_epoch_domain"] == "lv_web_hq"
    assert sol_1c_only["max_real_lv_epoch"] == baseline["max_real_lv_epoch"]

    # Solution 1A keeps every real Latvian domain <= 4.0 epochs and beats baseline on real-LV eff.
    assert sol_1a["max_real_lv_epoch"] <= 4.0
    assert sol_1a["real_lv_eff_b"] > baseline["real_lv_eff_b"]
    assert sol_1a["real_lv_efficiency"] > baseline["real_lv_efficiency"]
    assert sol_1a["total_eff_b"] > sol_1b["total_eff_b"]

    # Heterogeneous fleets (14x and 22x) use 100% of GPUs under 1A vs excluding 2x nodes under 1B.
    fleet_14x = {
        row["config_id"]: row for row in report["fleet_results"] if row["fleet"] == "mid_14x"
    }
    assert fleet_14x["sol_1a_diloco_100b"]["train_gpus"] == 14
    assert fleet_14x["sol_1a_diloco_100b"]["gpu_utilization_pct"] == 100.0
    assert fleet_14x["sol_1b_hsdp_sync_30b"]["train_gpus"] == 8
    assert fleet_14x["sol_1b_hsdp_sync_30b"]["gpu_utilization_pct"] < 60.0


def test_gpu_bench_pure_python_helpers_no_torch() -> None:
    p300 = MODEL_PRESETS["300m"].estimate_active_params()
    p1b = MODEL_PRESETS["1b"].estimate_active_params()
    assert 250_000_000 <= p300 <= 350_000_000
    assert 900_000_000 <= p1b <= 1_100_000_000

    assert step_flops(1_000_000_000, 1024) == pytest.approx(6e9 * 1024)
    # 50% MFU at 1B active in FP8 (733 TFLOP/s): 0.5 * 733e12 / 6e9 = 61,083.33 tok/s/GPU
    tps_50_fp8 = 0.5 * (L40S_FP8_TFLOPS * 1e12) / (6.0 * 1_000_000_000)
    assert compute_mfu(tps_50_fp8, 1_000_000_000, L40S_FP8_TFLOPS) == pytest.approx(50.0)
    assert compute_mfu(0.0, 1_000_000_000, L40S_BF16_TFLOPS) == 0.0

    slices = partition_indices(11, 4)
    assert slices == [(0, 3), (3, 6), (6, 9), (9, 11)]
    assert partition_indices(2, 5) == [(0, 1), (1, 2)]
    assert partition_indices(0, 4) == []

    parsed = parse_args(
        [
            "--mode",
            "streaming_diloco_ddp_fp8",
            "--model-preset",
            "300m",
            "--streaming-fragments",
            "6",
            "--precision",
            "bf16",
            "--nccl-timeout-sec",
            "90",
            "--compile",
        ]
    )
    assert parsed.mode == "streaming_diloco_ddp_fp8"
    assert parsed.model_preset == "300m"
    assert parsed.streaming_fragments == 6
    assert parsed.precision == "bf16"
    assert parsed.nccl_timeout_sec == 90
    assert parsed.fp8 is False
    assert parsed.compile is True

    parsed_fp8 = parse_args(["--mode", "hsdp_gradaccum_fp8", "--precision", "fp8"])
    assert parsed_fp8.precision == "fp8"
    assert parsed_fp8.nccl_timeout_sec == 0
