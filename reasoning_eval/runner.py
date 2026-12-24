"""Benchmark runner computing per-topology summaries and N=1 vs N=k scaling deltas."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Sequence

from .microworld import run_coupled_microworld
from .topologies import (
    run_coupled_drift,
    run_fault_aggregation,
    run_partitioned_causal,
)
from .types import CostBudget, ScalingReport, TopologySummary, TrialResult, mean_ci95


ENV_RUNNERS = {
    "partitioned_causal": run_partitioned_causal,
    "fault_aggregation": run_fault_aggregation,
    "coupled_drift": run_coupled_drift,
    "coupled_microworld": run_coupled_microworld,
}

DEFAULT_MATRIX: tuple[tuple[str, int], ...] = (
    ("solo", 1),
    ("naive_majority", 3),
    ("evidence_verifier", 3),
    ("evidence_verifier", 5),
)


def run_benchmark(
    seeds: Sequence[int] = tuple(range(101, 121)),
    envs: Sequence[str] = tuple(ENV_RUNNERS.keys()),
    matrix: Sequence[tuple[str, int]] = DEFAULT_MATRIX,
    budget: CostBudget | None = None,
) -> ScalingReport:
    """Execute matched seeds across all requested environments and topologies."""
    active_budget = budget or CostBudget()
    summaries: list[TopologySummary] = []

    for env_name in envs:
        runner = ENV_RUNNERS[env_name]
        for topology, num_agents in matrix:
            trials: list[TrialResult] = [
                runner(seed=s, topology=topology, num_agents=num_agents, budget=active_budget)
                for s in seeds
            ]
            n = len(trials)
            fault_vals = [t.fault_detected for t in trials if t.fault_detected is not None]
            drift_vals = [t.drift_recovered for t in trials if t.drift_recovered is not None]
            brier_vals = [t.brier_score for t in trials if t.brier_score is not None]

            summaries.append(
                TopologySummary(
                    env_name=env_name,
                    topology=topology,
                    num_agents=num_agents,
                    trials=n,
                    solve_rate=round(sum(1 for t in trials if t.solved) / n, 4),
                    mean_accuracy=round(sum(t.accuracy for t in trials) / n, 4),
                    mean_cost=round(sum(t.cost.composite_cost for t in trials) / n, 3),
                    mean_efficiency=round(sum(t.efficiency for t in trials) / n, 4),
                    fault_detection_rate=(
                        round(sum(1 for f in fault_vals if f) / len(fault_vals), 4) if fault_vals else None
                    ),
                    drift_recovery_rate=(
                        round(sum(1 for d in drift_vals if d) / len(drift_vals), 4) if drift_vals else None
                    ),
                    mean_brier=round(sum(brier_vals) / len(brier_vals), 4) if brier_vals else None,
                    accuracy_ci95=mean_ci95([t.accuracy for t in trials]),
                )
            )

    scaling_deltas: dict[str, dict[str, float]] = {}
    for env_name in envs:
        env_sums = [s for s in summaries if s.env_name == env_name]
        solo = next((s for s in env_sums if s.topology == "solo"), None)
        if solo is None:
            continue
        deltas: dict[str, float] = {}
        for s in env_sums:
            if s.topology == "solo":
                continue
            deltas[f"{s.topology}_N{s.num_agents}"] = round(s.mean_accuracy - solo.mean_accuracy, 4)
        scaling_deltas[env_name] = deltas

    return ScalingReport(seeds=list(seeds), summaries=summaries, scaling_deltas=scaling_deltas)


def format_report_table(report: ScalingReport) -> str:
    """Format a ScalingReport as a compact plain-text table."""
    lines = [
        f"Reasoning & Swarm Scaling Report ({len(report.seeds)} matched seeds)",
        "-" * 104,
        f"{'Environment':<20} {'Topology':<20} {'N':>2} {'Solve':>7} {'Acc':>7} {'+/-95%':>7} {'Cost':>7} {'Eff':>7} {'Fault':>7} {'Drift':>7}",
        "-" * 104,
    ]
    for s in report.summaries:
        fault = f"{s.fault_detection_rate:.2f}" if s.fault_detection_rate is not None else "  -  "
        drift = f"{s.drift_recovery_rate:.2f}" if s.drift_recovery_rate is not None else "  -  "
        ci = f"{s.accuracy_ci95:.3f}" if s.accuracy_ci95 is not None else "-"
        lines.append(
            f"{s.env_name:<20} {s.topology:<20} {s.num_agents:>2} "
            f"{s.solve_rate:>7.2f} {s.mean_accuracy:>7.2f} {ci:>7} {s.mean_cost:>7.2f} "
            f"{s.mean_efficiency:>7.3f} {fault:>7} {drift:>7}"
        )
    lines.append("-" * 104)
    lines.append("Scaling accuracy delta vs. solo (N=1):")
    for env_name, deltas in report.scaling_deltas.items():
        parts = ", ".join(f"{k}: {v:+.3f}" for k, v in deltas.items())
        lines.append(f"  {env_name:<20} -> {parts}")
    return "\n".join(lines)


def report_to_json(report: ScalingReport) -> str:
    return json.dumps(asdict(report), indent=2)
