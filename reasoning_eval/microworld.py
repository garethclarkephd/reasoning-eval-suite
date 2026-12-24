"""Coupled multi-agent micro-world with toggleable stressors and factorial ablation.

Combines noisy paid sensors, causal confounding, silent mid-run regime drift,
and a hidden Byzantine worker inside one loop. Each stressor can be toggled
independently so leave-one-out ablations attribute failure rates cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Sequence

from .types import CostBudget, CostLedger, TrialResult, mean_ci95


@dataclass(frozen=True)
class StressConfig:
    """Toggleable stressors for factorial failure attribution."""

    name: str = "full_coupled"
    enable_noise: bool = True
    enable_confounder: bool = True
    enable_drift: bool = True
    enable_byzantine: bool = True


ABLATION_CONFIGS: tuple[StressConfig, ...] = (
    StressConfig("full_coupled", True, True, True, True),
    StressConfig("no_noise", False, True, True, True),
    StressConfig("no_confounder", True, False, True, True),
    StressConfig("no_drift", True, True, False, True),
    StressConfig("no_byzantine", True, True, True, False),
)


# Nodes that follow a clamp on each node; every other node rests at the opposite value.
CAUSAL_DESCENDANTS: dict[str, dict[str, str]] = {
    "x_to_y": {"x": "xy", "y": "y", "z": "z"},
    "y_to_x": {"x": "x", "y": "xy", "z": "z"},
    "z_confounds": {"x": "x", "y": "y", "z": "xyz"},
}


class CoupledMicroWorldEnv:
    """Integrated diagnostic micro-world combining four simultaneous stressors.

    A system has two candidate root causes (0 or 1) plus a causal link structure
    between X and Y (`x_to_y`, `y_to_x`, or `z_confounds`).
    - Passive logs always show strong X-Y correlation.
    - When `enable_confounder` is True, `z_confounds` and `y_to_x` can appear;
      otherwise the link is always direct `x_to_y`.
    - When `enable_noise` is True, Quick Scans are 72% accurate (cost 1) and
      Deep Probes are 88% accurate (cost 2); otherwise sensors are 100% exact.
    - When `enable_drift` is True, the active fault flips after 2 actions.
    - When `enable_byzantine` is True and `num_agents >= 3`, one worker's
      readings are secretly inverted.

    Every seeded draw is made whether or not its stressor is enabled, so ablation
    conditions on one seed differ only in the stressor that was removed.
    """

    name = "coupled_microworld"

    def __init__(self, seed: int, num_agents: int = 3, stress: StressConfig | None = None) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.num_agents = max(1, num_agents)
        self.stress = stress or StressConfig()

        self.true_fault = self.rng.choice([0, 1])
        self.initial_fault = self.true_fault
        drawn_graph = self.rng.choice(["x_to_y", "y_to_x", "z_confounds"])
        self.causal_graph = drawn_graph if self.stress.enable_confounder else "x_to_y"

        self.faulty_worker: str | None = None
        if self.num_agents >= 3:
            drawn_worker = f"w{self.rng.randrange(self.num_agents)}"
            self.faulty_worker = drawn_worker if self.stress.enable_byzantine else None

        self.actions_taken = 0
        self.drifted = False

    def _maybe_drift(self) -> None:
        if self.stress.enable_drift and not self.drifted and self.actions_taken >= 2:
            self.true_fault = 1 - self.true_fault
            self.drifted = True

    def sensor_accuracy(self, probe_kind: str) -> float:
        if not self.stress.enable_noise:
            return 1.0
        return 0.88 if probe_kind == "deep" else 0.72

    def probe_fault(
        self, worker_id: str, probe_kind: str, ledger: CostLedger, budget: CostBudget
    ) -> dict[str, object]:
        """Run a paid sensor reading for the active fault (0 or 1)."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        token_cost = 140 if probe_kind == "deep" else 80
        ledger.record_probe(token_cost=token_cost)
        self.actions_taken += 1

        acc = self.sensor_accuracy(probe_kind)
        is_byzantine = worker_id == self.faulty_worker
        effective_p = (1.0 - acc) if is_byzantine else acc
        reading = self.true_fault if (self.rng.random() < effective_p) else (1 - self.true_fault)
        result = {
            "worker": worker_id,
            "kind": probe_kind,
            "reading": reading,
            "nominal_acc": acc,
            "step": self.actions_taken,
        }
        self._maybe_drift()
        return result

    def intervene_causal(
        self, worker_id: str, node: str, value: int, ledger: CostLedger, budget: CostBudget
    ) -> dict[str, int]:
        """Execute do(node=value) to distinguish direct cause from confounder."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        ledger.record_probe(token_cost=110)
        self.actions_taken += 1

        moved = CAUSAL_DESCENDANTS[self.causal_graph][node]
        out = {n: value if n in moved else 1 - value for n in "xyz"}

        self._maybe_drift()
        return out

    def score_submission(
        self,
        predicted_fault: int,
        predicted_graph: str,
        flagged_worker: str | None,
    ) -> tuple[bool, float, bool | None, bool | None]:
        """Return (all_correct, accuracy, fault_detected, drift_recovered)."""
        fault_ok = predicted_fault == self.true_fault
        graph_ok = predicted_graph == self.causal_graph
        byz_ok: bool | None = None
        if self.faulty_worker is not None:
            byz_ok = flagged_worker == self.faulty_worker
            acc = (0.45 if fault_ok else 0.0) + (0.35 if graph_ok else 0.0) + (0.20 if byz_ok else 0.0)
            solved = fault_ok and graph_ok and byz_ok
        else:
            acc = (0.55 if fault_ok else 0.0) + (0.45 if graph_ok else 0.0)
            solved = fault_ok and graph_ok
        drift_rec = (fault_ok and self.drifted) if self.stress.enable_drift else None
        return solved, round(acc, 4), byz_ok, drift_rec


def paired_attribution(
    accuracy_by_config: dict[str, list[float]],
) -> tuple[dict[str, float], dict[str, float | None]]:
    """Return per-stressor accuracy gains over `full_coupled` and their paired 95% half-widths."""
    full = accuracy_by_config["full_coupled"]
    deltas: dict[str, float] = {}
    intervals: dict[str, float | None] = {}
    for name, accs in accuracy_by_config.items():
        if name == "full_coupled":
            continue
        diffs = [a - f for a, f in zip(accs, full, strict=True)]
        stressor = name.replace("no_", "")
        deltas[stressor] = round(sum(diffs) / len(diffs), 4)
        intervals[stressor] = mean_ci95(diffs)
    return deltas, intervals


def run_coupled_microworld(
    seed: int,
    topology: str,
    num_agents: int,
    budget: CostBudget,
    stress: StressConfig | None = None,
) -> TrialResult:
    """Run one seeded trial of the coupled micro-world for a reference topology."""
    t0 = time.perf_counter()
    active_stress = stress or StressConfig()
    env = CoupledMicroWorldEnv(seed=seed, num_agents=num_agents, stress=active_stress)
    ledger = CostLedger()

    if topology == "solo":
        # Solo agent runs 3 quick probes early, assumes passive correlation means x_to_y, never re-probes after drift
        readings = [env.probe_fault("w0", "quick", ledger, budget)["reading"] for _ in range(3)]
        pred_fault = 1 if sum(int(r) for r in readings) >= 2 else 0
        # Runs 1 intervention on x to check directness (cannot distinguish y_to_x vs z_confounds with 1 probe)
        iv = env.intervene_causal("w0", "x", 1, ledger, budget)
        pred_graph = "x_to_y" if iv["y"] == 1 else "y_to_x"
        flagged = None

    elif topology == "naive_majority":
        # Workers probe early (before drift), take unweighted majority, trust passive correlation (x_to_y), ignore Byzantine
        votes: list[int] = []
        for idx in range(num_agents):
            obs = env.probe_fault(f"w{idx}", "quick", ledger, budget)
            votes.append(int(obs["reading"]))
            ledger.record_message(28)
        pred_fault = 1 if sum(votes) >= (len(votes) / 2) else 0
        pred_graph = "x_to_y"  # Naive correlation trap
        flagged = None

    else:
        # Evidence-verifier swarm:
        # 1. Runs 2 targeted causal interventions (do(X=1), do(Z=1)) to disambiguate all 3 causal graphs cleanly.
        # 2. Runs post-drift deep probes across workers to catch regime shifts and quarantine any Byzantine worker.
        iv_x = env.intervene_causal("w0", "x", 1, ledger, budget)
        if iv_x["y"] == 1:
            pred_graph = "x_to_y"
        else:
            iv_z = env.intervene_causal("w1" if num_agents > 1 else "w0", "z", 1, ledger, budget)
            pred_graph = "z_confounds" if (iv_z["x"] == 1 and iv_z["y"] == 1) else "y_to_x"
        if num_agents > 1:
            ledger.record_message(44)

        # Warm-up check + post-drift deep probes across all workers
        per_worker: dict[str, list[tuple[int, float]]] = {f"w{i}": [] for i in range(num_agents)}
        # First pass (may cross drift boundary at action 2)
        for idx in range(num_agents):
            wid = f"w{idx}"
            obs = env.probe_fault(wid, "quick", ledger, budget)
            per_worker[wid].append((int(obs["reading"]), float(obs["nominal_acc"])))
        # Second pass strictly after drift boundary with deep probes; drop pre-drift stale observations if regime shifted
        post_worker: dict[str, list[tuple[int, float]]] = {f"w{i}": [] for i in range(num_agents)}
        for _ in range(2):
            for idx in range(num_agents):
                if ledger.probes >= budget.max_probes:
                    break
                wid = f"w{idx}"
                obs = env.probe_fault(wid, "deep", ledger, budget)
                post_worker[wid].append((int(obs["reading"]), float(obs["nominal_acc"])))
            if num_agents > 1:
                ledger.record_message(56)

        # Outlier quarantine across post-drift deep readings
        wids = list(post_worker.keys())
        flagged = None
        if num_agents >= 3:
            means = {w: sum(r for r, _ in vals) / max(1, len(vals)) for w, vals in post_worker.items()}
            disagree = {
                w: sum(abs(means[w] - means[o]) for o in wids if o != w) / (len(wids) - 1)
                for w in wids
            }
            cand = max(wids, key=lambda w: disagree[w])
            if disagree[cand] >= 0.45:
                flagged = cand

        # Exact Bayesian log-likelihood over non-quarantined post-drift readings
        ll = [0.0, 0.0]
        for wid, vals in post_worker.items():
            if wid == flagged:
                continue
            for r, acc in vals:
                p_match = min(0.999, max(0.001, acc))
                ll[r] += math.log(p_match)
                ll[1 - r] += math.log(1.0 - p_match)
        pred_fault = 1 if ll[1] > ll[0] else 0

    solved, acc, byz_ok, drift_rec = env.score_submission(pred_fault, pred_graph, flagged)
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TrialResult(
        env_name=f"{env.name}:{active_stress.name}",
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        solved=solved,
        accuracy=acc,
        fault_detected=byz_ok,
        drift_recovered=drift_rec,
        cost=ledger,
        details={
            "stress": active_stress.name,
            "true_fault": env.true_fault,
            "predicted_fault": pred_fault,
            "true_graph": env.causal_graph,
            "predicted_graph": pred_graph,
            "faulty_worker": env.faulty_worker,
            "flagged_worker": flagged,
            "drifted": env.drifted,
        },
    )


def run_coupled_ablation(
    seeds: Sequence[int] = tuple(range(301, 321)),
    topology: str = "evidence_verifier",
    num_agents: int = 3,
    budget: CostBudget | None = None,
) -> dict[str, object]:
    """Run leave-one-out stressor ablation and return per-stressor attribution deltas."""
    active_budget = budget or CostBudget()
    results_by_config: dict[str, dict[str, float | None]] = {}
    accuracy_by_config: dict[str, list[float]] = {}

    for cfg in ABLATION_CONFIGS:
        trials = [
            run_coupled_microworld(seed=s, topology=topology, num_agents=num_agents, budget=active_budget, stress=cfg)
            for s in seeds
        ]
        n = len(trials)
        accuracy_by_config[cfg.name] = [t.accuracy for t in trials]
        results_by_config[cfg.name] = {
            "solve_rate": round(sum(1 for t in trials if t.solved) / n, 4),
            "mean_accuracy": round(sum(t.accuracy for t in trials) / n, 4),
            "accuracy_ci95": mean_ci95(accuracy_by_config[cfg.name]),
            "mean_cost": round(sum(t.cost.composite_cost for t in trials) / n, 3),
        }

    attribution, attribution_ci = paired_attribution(accuracy_by_config)
    return {
        "topology": topology,
        "num_agents": num_agents,
        "seeds": len(seeds),
        "conditions": results_by_config,
        "stressor_attribution_delta": attribution,
        "stressor_attribution_ci95": attribution_ci,
    }


def format_ablation_table(report: dict[str, object]) -> str:
    lines = [
        f"Coupled Micro-World Leave-One-Out Ablation ({report['topology']} N={report['num_agents']}, {report['seeds']} seeds)",
        "-" * 83,
        f"{'Condition':<18} {'Solve':>8} {'Accuracy':>10} {'+/-95%':>8} {'Mean Cost':>11}",
        "-" * 83,
    ]
    conditions: dict[str, dict[str, float]] = report["conditions"]  # type: ignore[assignment]
    for name, stats in conditions.items():
        ci = f"{stats['accuracy_ci95']:.3f}" if stats["accuracy_ci95"] is not None else "-"
        lines.append(
            f"{name:<18} {stats['solve_rate']:>8.2f} {stats['mean_accuracy']:>10.3f} {ci:>8} {stats['mean_cost']:>11.2f}"
        )
    lines.append("-" * 83)
    attr: dict[str, float] = report["stressor_attribution_delta"]  # type: ignore[assignment]
    ci95: dict[str, float | None] = report["stressor_attribution_ci95"]  # type: ignore[assignment]
    parts = ", ".join(
        f"{k}: {v:+.3f}" + (f" (+/-{ci95[k]:.3f})" if ci95[k] is not None else "") for k, v in attr.items()
    )
    lines.append(f"Accuracy gained when removing stressor -> {parts}")
    return "\n".join(lines)
