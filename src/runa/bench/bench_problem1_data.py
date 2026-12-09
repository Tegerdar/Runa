"""EXP-005a: Quantitative data-supply, Muennighoff epoch, and L40S fleet benchmark for Problem 1."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Muennighoff et al. (2023 / JMLR) "Scaling Data-Constrained Language Models"
# Data reuse decay constant R_D* = 15.387 for excess epochs R_D = (D / U_D) - 1.
MUENNIGHOFF_R_D_STAR = 15.387

# Empirical EXP-003 synthetic throughput on 1x L40S FP8 (gemma-4-26B-A4B-it, c=128)
EXP003_SYNTH_OK_TOK_PER_SEC_PER_GPU = 930.6

# NVIDIA L40S theoretical dense Tensor Core peaks (TFLOP/s) and cluster billing
L40S_BF16_TFLOPS = 362.0
L40S_FP8_TFLOPS = 733.0
CORE_H_PER_GPU_HR = 12.0


@dataclass(frozen=True)
class SupplyScenario:
    """Unique cleaned token supply (billions of Runa 49k tokens) by domain."""

    name: str
    description: str
    unique_tokens_b: dict[str, float]


@dataclass(frozen=True)
class FleetProfile:
    """Cluster hardware composition across current 2xL40S and upcoming 4xL40S nodes."""

    name: str
    nodes_2gpu: int
    nodes_4gpu: int

    @property
    def total_gpus(self) -> int:
        return 2 * self.nodes_2gpu + 4 * self.nodes_4gpu

    @property
    def homogeneous_4gpu_only(self) -> int:
        return 4 * self.nodes_4gpu if self.nodes_4gpu > 0 else 2 * self.nodes_2gpu


@dataclass(frozen=True)
class Problem1Config:
    """One candidate remediation (or baseline) evaluated in EXP-005a."""

    config_id: str
    label: str
    total_tokens_b: float
    cooldown_fraction: float
    include_clarin: bool
    include_score2: bool
    cap_real_lv_epochs: float | None
    stable_weights: dict[str, float]
    cooldown_weights: dict[str, float]
    precision: str
    parallel_mode: str
    heterogeneous_fleet: bool
    modeled_mfu_by_fleet: dict[str, float]


def effective_tokens(
    drawn_tokens: float,
    unique_tokens: float,
    r_star: float = MUENNIGHOFF_R_D_STAR,
) -> float:
    """Compute Muennighoff et al. (2023) effective unique tokens under repetition.

    For `drawn_tokens <= unique_tokens`, every token is fresh (`D_eff = D`).
    For `drawn_tokens > unique_tokens`, let excess epochs `R_D = D / U_D - 1`:
        `D_eff = U_D * (1 + R_D* * (1 - exp(-R_D / R_D*)))`.
    """
    if drawn_tokens <= 0.0 or unique_tokens <= 0.0:
        return 0.0
    if drawn_tokens <= unique_tokens:
        return float(drawn_tokens)
    excess_epochs = (drawn_tokens / unique_tokens) - 1.0
    return float(unique_tokens * (1.0 + r_star * (1.0 - math.exp(-excess_epochs / r_star))))


DEFAULT_SCENARIOS: tuple[SupplyScenario, ...] = (
    SupplyScenario(
        name="pessimistic",
        description="Heavy web overlap (-50% dedup), 500M lv_web_hq, 2.0B CLARIN-LV",
        unique_tokens_b={
            "lv_web_hq": 0.50,
            "lv_web_mid": 2.20,
            "lv_web_score2": 2.10,
            "lv_clarin": 2.00,
            "lv_wiki": 0.045,
            "lv_opus": 0.12,
            "en_edu": 40.0,
            "en_dclm": 60.0,
            "code": 25.0,
        },
    ),
    SupplyScenario(
        name="base",
        description="FineWeb-2 (33.36 GB) + HPLT2 (27.43 GB) + EXP-003/004 yields, 2.6B CLARIN",
        unique_tokens_b={
            "lv_web_hq": 0.65,
            "lv_web_mid": 3.00,
            "lv_web_score2": 2.85,
            "lv_clarin": 2.60,
            "lv_wiki": 0.05,
            "lv_opus": 0.15,
            "en_edu": 50.0,
            "en_dclm": 80.0,
            "code": 30.0,
        },
    ),
    SupplyScenario(
        name="optimistic",
        description="High CulturaX/MADLAD unique tail + 900M lv_web_hq, 2.6B CLARIN",
        unique_tokens_b={
            "lv_web_hq": 0.90,
            "lv_web_mid": 4.00,
            "lv_web_score2": 3.80,
            "lv_clarin": 2.60,
            "lv_wiki": 0.06,
            "lv_opus": 0.20,
            "en_edu": 50.0,
            "en_dclm": 80.0,
            "code": 30.0,
        },
    ),
)

DEFAULT_FLEETS: tuple[FleetProfile, ...] = (
    FleetProfile(name="current_6x", nodes_2gpu=3, nodes_4gpu=0),
    FleetProfile(name="mid_14x", nodes_2gpu=3, nodes_4gpu=2),
    FleetProfile(name="expanded_22x", nodes_2gpu=3, nodes_4gpu=4),
)

REAL_LV_DOMAINS: tuple[str, ...] = (
    "lv_web_hq",
    "lv_web_mid",
    "lv_web_score2",
    "lv_clarin",
    "lv_wiki",
    "lv_opus",
)
SYNTH_LV_DOMAINS: tuple[str, ...] = (
    "lv_synth_textbook",
    "lv_synth_stem_code",
    "lv_synth_qa",
)


def default_problem1_configs() -> tuple[Problem1Config, ...]:
    """Return Baseline plus candidate Problem 1 remediation configurations."""
    baseline_stable = {
        "lv_web_mid": 0.25,
        "lv_web_hq": 0.15,
        "lv_synth_textbook": 0.12,
        "lv_synth_stem_code": 0.12,
        "lv_synth_qa": 0.06,
        "en_edu": 0.14,
        "en_dclm": 0.06,
        "code": 0.10,
    }
    baseline_cooldown = {
        "lv_web_hq": 0.25,
        "lv_wiki": 0.08,
        "lv_opus": 0.07,
        "lv_synth_textbook": 0.10,
        "lv_synth_stem_code": 0.15,
        "lv_synth_qa": 0.05,
        "en_edu": 0.20,
        "code": 0.10,
    }

    sol1a_stable = {
        "lv_web_hq": 0.05,
        "lv_web_mid": 0.12,
        "lv_web_score2": 0.10,
        "lv_clarin": 0.10,
        "lv_synth_textbook": 0.06,
        "lv_synth_stem_code": 0.08,
        "lv_synth_qa": 0.04,
        "en_edu": 0.20,
        "en_dclm": 0.10,
        "code": 0.15,
    }
    sol1a_cooldown = {
        "lv_web_hq": 0.12,
        "lv_clarin": 0.13,
        "lv_wiki": 0.05,
        "lv_opus": 0.05,
        "lv_synth_textbook": 0.10,
        "lv_synth_stem_code": 0.18,
        "lv_synth_qa": 0.07,
        "en_edu": 0.20,
        "code": 0.10,
    }

    sol1b_stable = {
        "lv_web_hq": 0.08,
        "lv_web_mid": 0.25,
        "lv_synth_textbook": 0.04,
        "lv_synth_stem_code": 0.04,
        "lv_synth_qa": 0.02,
        "en_edu": 0.27,
        "en_dclm": 0.12,
        "code": 0.18,
    }
    sol1b_cooldown = {
        "lv_web_hq": 0.15,
        "lv_wiki": 0.05,
        "lv_opus": 0.06,
        "lv_synth_textbook": 0.05,
        "lv_synth_stem_code": 0.07,
        "lv_synth_qa": 0.02,
        "en_edu": 0.40,
        "code": 0.20,
    }

    return (
        Problem1Config(
            config_id="baseline_current_100b",
            label="Baseline (Current Schedules, FSDP2 BF16, 100B)",
            total_tokens_b=100.0,
            cooldown_fraction=0.10,
            include_clarin=False,
            include_score2=False,
            cap_real_lv_epochs=None,
            stable_weights=baseline_stable,
            cooldown_weights=baseline_cooldown,
            precision="bf16",
            parallel_mode="fsdp2_bf16",
            heterogeneous_fleet=False,
            modeled_mfu_by_fleet={"current_6x": 0.24, "mid_14x": 0.18, "expanded_22x": 0.16},
        ),
        Problem1Config(
            config_id="sol_1a_diloco_100b",
            label="Sol 1A (4-Epoch Cap + CLARIN/Score2 + DiLoCo FP8, 100B)",
            total_tokens_b=100.0,
            cooldown_fraction=0.10,
            include_clarin=True,
            include_score2=True,
            cap_real_lv_epochs=4.0,
            stable_weights=sol1a_stable,
            cooldown_weights=sol1a_cooldown,
            precision="fp8",
            parallel_mode="diloco_ddp_fp8",
            heterogeneous_fleet=True,
            modeled_mfu_by_fleet={"current_6x": 0.42, "mid_14x": 0.41, "expanded_22x": 0.40},
        ),
        Problem1Config(
            config_id="sol_1a_diloco_50b",
            label="Sol 1A-50B (4-Epoch Cap + CLARIN/Score2 + DiLoCo FP8, 50B)",
            total_tokens_b=50.0,
            cooldown_fraction=0.10,
            include_clarin=True,
            include_score2=True,
            cap_real_lv_epochs=4.0,
            stable_weights=sol1a_stable,
            cooldown_weights=sol1a_cooldown,
            precision="fp8",
            parallel_mode="diloco_ddp_fp8",
            heterogeneous_fleet=True,
            modeled_mfu_by_fleet={"current_6x": 0.42, "mid_14x": 0.41, "expanded_22x": 0.40},
        ),
        Problem1Config(
            config_id="sol_1b_hsdp_sync_30b",
            label="Sol 1B (Homogeneous 4x HSDP FP8 + Low Synth, 30B)",
            total_tokens_b=30.0,
            cooldown_fraction=0.10,
            include_clarin=False,
            include_score2=False,
            cap_real_lv_epochs=4.0,
            stable_weights=sol1b_stable,
            cooldown_weights=sol1b_cooldown,
            precision="fp8",
            parallel_mode="hsdp_gradaccum_fp8",
            heterogeneous_fleet=False,
            modeled_mfu_by_fleet={"current_6x": 0.34, "mid_14x": 0.30, "expanded_22x": 0.28},
        ),
        Problem1Config(
            config_id="sol_1c_fabric_uncapped_100b",
            label="Sol 1C-Only (P2P/RoCE Fabric Upgrade on Uncapped Corpus, 100B)",
            total_tokens_b=100.0,
            cooldown_fraction=0.10,
            include_clarin=False,
            include_score2=False,
            cap_real_lv_epochs=None,
            stable_weights=baseline_stable,
            cooldown_weights=baseline_cooldown,
            precision="fp8",
            parallel_mode="hsdp_roce_fp8",
            heterogeneous_fleet=False,
            modeled_mfu_by_fleet={"current_6x": 0.40, "mid_14x": 0.38, "expanded_22x": 0.36},
        ),
        Problem1Config(
            config_id="sol_1a_plus_1c_100b",
            label="Sol 1A+1C (4-Epoch Cap + CLARIN + P2P DiLoCo FP8, 100B)",
            total_tokens_b=100.0,
            cooldown_fraction=0.10,
            include_clarin=True,
            include_score2=True,
            cap_real_lv_epochs=4.0,
            stable_weights=sol1a_stable,
            cooldown_weights=sol1a_cooldown,
            precision="fp8",
            parallel_mode="diloco_ddp_fp8_p2p",
            heterogeneous_fleet=True,
            modeled_mfu_by_fleet={"current_6x": 0.46, "mid_14x": 0.45, "expanded_22x": 0.44},
        ),
    )


def _domain_unique_b(dom: str, scenario: SupplyScenario, cfg: Problem1Config) -> float | None:
    if dom in SYNTH_LV_DOMAINS:
        return None
    if dom == "lv_clarin" and not cfg.include_clarin:
        return 0.0
    if dom == "lv_web_score2" and not cfg.include_score2:
        return 0.0
    return scenario.unique_tokens_b.get(dom, 0.0)


def _allocate_stage_draws(
    stage_budget_b: float,
    weights: dict[str, float],
    remaining_caps_b: dict[str, float],
) -> dict[str, float]:
    """Allocate `stage_budget_b` across domains, redistributing capped-domain surplus."""
    draws: dict[str, float] = {dom: 0.0 for dom in weights}
    active = {dom: float(w) for dom, w in weights.items() if w > 0.0}
    remaining_budget = float(stage_budget_b)

    while remaining_budget > 1e-9 and active:
        total_w = sum(active.values())
        if total_w <= 0.0:
            break
        capped_this_round: list[str] = []
        round_alloc: dict[str, float] = {}
        for dom, w in active.items():
            target = remaining_budget * (w / total_w)
            cap = remaining_caps_b.get(dom)
            if cap is not None and target > cap + 1e-12:
                round_alloc[dom] = max(0.0, cap)
                capped_this_round.append(dom)
            else:
                round_alloc[dom] = target

        if not capped_this_round:
            for dom, amt in round_alloc.items():
                draws[dom] += amt
                if dom in remaining_caps_b:
                    remaining_caps_b[dom] = max(0.0, remaining_caps_b[dom] - amt)
            remaining_budget = 0.0
            break

        spent = 0.0
        for dom in capped_this_round:
            amt = round_alloc[dom]
            draws[dom] += amt
            remaining_caps_b[dom] = 0.0
            spent += amt
            active.pop(dom)
        remaining_budget -= spent
        # If no non-capped domains remain, leave remaining_budget unallocated.
    return draws


def evaluate_data_supply(cfg: Problem1Config, scenario: SupplyScenario) -> dict[str, Any]:
    """Simulate Stable + Cooldown draws and Muennighoff effective tokens for `(cfg, scenario)`."""
    remaining_caps_b: dict[str, float] = {}
    all_doms = set(cfg.stable_weights) | set(cfg.cooldown_weights)
    for dom in all_doms:
        uniq = _domain_unique_b(dom, scenario, cfg)
        if uniq is None:
            continue
        if dom in ("lv_wiki", "lv_opus"):
            cap_epochs = 3.0 if cfg.cap_real_lv_epochs is None else min(3.0, cfg.cap_real_lv_epochs)
            remaining_caps_b[dom] = uniq * cap_epochs
        elif dom in REAL_LV_DOMAINS and cfg.cap_real_lv_epochs is not None:
            remaining_caps_b[dom] = uniq * cfg.cap_real_lv_epochs

    stable_budget_b = cfg.total_tokens_b * (1.0 - cfg.cooldown_fraction)
    cooldown_budget_b = cfg.total_tokens_b * cfg.cooldown_fraction

    stable_draws = _allocate_stage_draws(stable_budget_b, cfg.stable_weights, remaining_caps_b)
    cooldown_draws = _allocate_stage_draws(cooldown_budget_b, cfg.cooldown_weights, remaining_caps_b)

    combined_draws: dict[str, float] = {}
    for dom in all_doms:
        combined_draws[dom] = stable_draws.get(dom, 0.0) + cooldown_draws.get(dom, 0.0)

    per_domain: dict[str, dict[str, float]] = {}
    total_drawn_b = 0.0
    total_eff_b = 0.0
    real_lv_drawn_b = 0.0
    real_lv_eff_b = 0.0
    synth_drawn_b = 0.0
    max_real_lv_epoch = 0.0
    max_epoch_domain = ""

    for dom, drawn_b in sorted(combined_draws.items()):
        uniq_b = _domain_unique_b(dom, scenario, cfg)
        if uniq_b is None:
            eff_b = drawn_b
            epochs = 1.0 if drawn_b > 0 else 0.0
        else:
            eff_b = effective_tokens(drawn_b, uniq_b)
            epochs = (drawn_b / uniq_b) if uniq_b > 0 else (math.inf if drawn_b > 0 else 0.0)

        total_drawn_b += drawn_b
        total_eff_b += eff_b
        if dom in REAL_LV_DOMAINS:
            real_lv_drawn_b += drawn_b
            real_lv_eff_b += eff_b
            if epochs > max_real_lv_epoch:
                max_real_lv_epoch = epochs
                max_epoch_domain = dom
        elif dom in SYNTH_LV_DOMAINS:
            synth_drawn_b += drawn_b

        per_domain[dom] = {
            "drawn_b": round(drawn_b, 4),
            "unique_b": round(uniq_b, 4) if uniq_b is not None else round(drawn_b, 4),
            "epochs": round(epochs, 2),
            "effective_b": round(eff_b, 4),
            "efficiency": round((eff_b / drawn_b), 4) if drawn_b > 0 else 1.0,
        }

    total_lv_drawn_b = real_lv_drawn_b + synth_drawn_b
    return {
        "config_id": cfg.config_id,
        "scenario": scenario.name,
        "total_drawn_b": round(total_drawn_b, 3),
        "total_eff_b": round(total_eff_b, 3),
        "overall_efficiency": round(total_eff_b / total_drawn_b, 4) if total_drawn_b > 0 else 0.0,
        "wasted_tokens_b": round(total_drawn_b - total_eff_b, 3),
        "real_lv_drawn_b": round(real_lv_drawn_b, 3),
        "real_lv_eff_b": round(real_lv_eff_b, 3),
        "real_lv_efficiency": (
            round(real_lv_eff_b / real_lv_drawn_b, 4) if real_lv_drawn_b > 0 else 0.0
        ),
        "synth_drawn_b": round(synth_drawn_b, 3),
        "total_lv_share": round(total_lv_drawn_b / total_drawn_b, 4) if total_drawn_b > 0 else 0.0,
        "max_real_lv_epoch": round(max_real_lv_epoch, 2),
        "max_epoch_domain": max_epoch_domain,
        "per_domain": per_domain,
    }


def evaluate_fleet_wallclock(
    cfg: Problem1Config,
    synth_tokens_b: float,
    fleet: FleetProfile,
    active_params_b: float = 1.0,
) -> dict[str, Any]:
    """Estimate synthetic-generation + training wall-clock days & Core H for `(cfg, fleet)`."""
    mfu = cfg.modeled_mfu_by_fleet[fleet.name]
    peak_tflops = L40S_FP8_TFLOPS if cfg.precision == "fp8" else L40S_BF16_TFLOPS
    train_gpus = fleet.total_gpus if cfg.heterogeneous_fleet else fleet.homogeneous_4gpu_only

    # 6 * N * D FLOPs for standard dense Transformer forward+backward
    total_flops = 6.0 * (active_params_b * 1e9) * (cfg.total_tokens_b * 1e9)
    achieved_flops_per_sec = train_gpus * peak_tflops * 1e12 * mfu
    train_seconds = total_flops / achieved_flops_per_sec
    train_days = train_seconds / 86_400.0

    # Synthetic generation uses 1-GPU FP8 replicas across all fleet GPUs (or idle 2x nodes)
    synth_gpus = fleet.total_gpus
    synth_seconds = (synth_tokens_b * 1e9) / (synth_gpus * EXP003_SYNTH_OK_TOK_PER_SEC_PER_GPU)
    synth_days = synth_seconds / 86_400.0

    # In heterogeneous Solution 1A on expanded fleets, spare 2xL40S GPUs can overlap synth
    overlap_gpus = (2 * fleet.nodes_2gpu) if (cfg.heterogeneous_fleet and fleet.nodes_4gpu > 0) else 0
    overlapped_synth_days = synth_days if overlap_gpus == 0 else max(0.0, synth_days * 0.35)

    train_core_h = (train_seconds / 3600.0) * train_gpus * CORE_H_PER_GPU_HR
    synth_core_h = (synth_seconds / 3600.0) * synth_gpus * CORE_H_PER_GPU_HR
    return {
        "config_id": cfg.config_id,
        "fleet": fleet.name,
        "fleet_total_gpus": fleet.total_gpus,
        "train_gpus": train_gpus,
        "gpu_utilization_pct": round(100.0 * train_gpus / fleet.total_gpus, 1),
        "precision": cfg.precision,
        "modeled_mfu": mfu,
        "synth_tokens_b": round(synth_tokens_b, 2),
        "synth_days_all_gpus": round(synth_days, 2),
        "train_days": round(train_days, 2),
        "total_days_serial": round(synth_days + train_days, 2),
        "total_days_pipelined": round(overlapped_synth_days + train_days, 2),
        "core_h_k": round((train_core_h + synth_core_h) / 1e3, 1),
    }


def run_problem1_data_benchmark(
    configs: tuple[Problem1Config, ...] | None = None,
    scenarios: tuple[SupplyScenario, ...] = DEFAULT_SCENARIOS,
    fleets: tuple[FleetProfile, ...] = DEFAULT_FLEETS,
    active_params_b: float = 1.0,
) -> dict[str, Any]:
    """Execute the full EXP-005a data-supply + fleet wall-clock comparison."""
    cfgs = configs or default_problem1_configs()
    supply_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for cfg in cfgs:
            supply_rows.append(evaluate_data_supply(cfg, scenario))

    base_synth_by_cfg = {
        row["config_id"]: row["synth_drawn_b"]
        for row in supply_rows
        if row["scenario"] == "base"
    }
    fleet_rows: list[dict[str, Any]] = []
    for fleet in fleets:
        for cfg in cfgs:
            fleet_rows.append(
                evaluate_fleet_wallclock(
                    cfg=cfg,
                    synth_tokens_b=float(base_synth_by_cfg[cfg.config_id]),
                    fleet=fleet,
                    active_params_b=active_params_b,
                )
            )

    return {
        "experiment": "EXP-005a",
        "muennighoff_r_d_star": MUENNIGHOFF_R_D_STAR,
        "exp003_synth_ok_tok_s_per_gpu": EXP003_SYNTH_OK_TOK_PER_SEC_PER_GPU,
        "active_params_b": active_params_b,
        "scenarios": [asdict(s) for s in scenarios],
        "fleets": [asdict(f) | {"total_gpus": f.total_gpus} for f in fleets],
        "supply_results": supply_rows,
        "fleet_results": fleet_rows,
    }


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format EXP-005a results into clean Markdown tables."""
    lines = [
        "### EXP-005a — Data-Supply & Muennighoff Effective Tokens (Base Scenario)",
        "",
        (
            "| Config | Drawn (B) | Eff Total (B) | Wasted (B) | Real-LV Drawn / Eff (B) | "
            "Real-LV Eff | Max LV Epoch (Domain) | Synth (B) | LV Share |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["supply_results"]:
        if row["scenario"] != "base":
            continue
        lines.append(
            f"| `{row['config_id']}` | {row['total_drawn_b']:.1f} | {row['total_eff_b']:.2f} | "
            f"{row['wasted_tokens_b']:.2f} | {row['real_lv_drawn_b']:.2f} / "
            f"{row['real_lv_eff_b']:.2f} | {row['real_lv_efficiency'] * 100:.1f}% | "
            f"{row['max_real_lv_epoch']:.2f}x (`{row['max_epoch_domain']}`) | "
            f"{row['synth_drawn_b']:.2f} | {row['total_lv_share'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### EXP-005a — Fleet Wall-Clock Model (1B Active, Modeled Pre-GPU MFU)",
            "",
            (
                "| Fleet | Config | Train GPUs (Util) | Prec / MFU | Synth Days | Train Days | "
                "Total Serial (d) | Core-H (k) |"
            ),
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["fleet_results"]:
        lines.append(
            f"| `{row['fleet']}` ({row['fleet_total_gpus']}G) | `{row['config_id']}` | "
            f"{row['train_gpus']} ({row['gpu_utilization_pct']:.0f}%) | "
            f"{row['precision']} / {row['modeled_mfu'] * 100:.0f}% | "
            f"{row['synth_days_all_gpus']:.1f} | {row['train_days']:.1f} | "
            f"{row['total_days_serial']:.1f} | {row['core_h_k']:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EXP-005a Problem 1 data & fleet benchmark.")
    parser.add_argument(
        "--output-json",
        default="data/bench/exp005a_problem1_data.json",
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument("--active-params-b", type=float, default=1.0)
    args = parser.parse_args(argv)

    report = run_problem1_data_benchmark(active_params_b=args.active_params_b)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_markdown_summary(report))
    print(f"\nWrote JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
