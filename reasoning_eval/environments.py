"""Seeded, deterministic swarm reasoning environments.

Each environment tests a collective reasoning faculty under strict observability
partitions, noisy evidence, Byzantine worker faults, or silent upstream drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable

from .types import CostBudget, CostLedger


SWITCH_NAMES = ("A", "B", "C", "D")
ALL_16_INPUTS: list[tuple[bool, bool, bool, bool]] = [
    (bool(m & 8), bool(m & 4), bool(m & 2), bool(m & 1)) for m in range(16)
]


@dataclass(frozen=True)
class CausalRule:
    rule_id: str
    label: str
    active_vars: tuple[int, int]
    eval_fn: Callable[[tuple[bool, bool, bool, bool]], bool]


def build_causal_hypotheses() -> list[CausalRule]:
    """Return the 30 uniquely identifiable two-variable causal rules over A..D."""
    hyps: list[CausalRule] = []
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = SWITCH_NAMES[i], SWITCH_NAMES[j]
            hyps.append(CausalRule(f"AND_{i}_{j}", f"{a} AND {b}", (i, j), lambda v, i=i, j=j: v[i] and v[j]))
            hyps.append(CausalRule(f"OR_{i}_{j}", f"{a} OR {b}", (i, j), lambda v, i=i, j=j: v[i] or v[j]))
            hyps.append(CausalRule(f"XOR_{i}_{j}", f"{a} XOR {b}", (i, j), lambda v, i=i, j=j: v[i] != v[j]))
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            a, b = SWITCH_NAMES[i], SWITCH_NAMES[j]
            hyps.append(
                CausalRule(f"BLK_{i}_{j}", f"{a} AND NOT {b}", (i, j), lambda v, i=i, j=j: v[i] and not v[j])
            )
    return hyps


def expected_info_gain(vec: tuple[bool, bool, bool, bool], consistent: list[CausalRule]) -> float:
    """Compute exact Shannon entropy reduction (bits) for probing `vec`."""
    if len(consistent) <= 1:
        return 0.0
    ones = sum(1 for h in consistent if h.eval_fn(vec))
    p1 = ones / len(consistent)
    p0 = 1.0 - p1
    h = 0.0
    if p1 > 0:
        h -= p1 * math.log2(p1)
    if p0 > 0:
        h -= p0 * math.log2(p0)
    return h


class PartitionedCausalEnv:
    """4-switch causal discovery with strict per-worker intervention partitions.

    When `num_agents > 1`, each worker can only modify its assigned switch subset
    directly. Discovering the rule requires either coordinating joint switch states
    across workers or pooling observations across partitions.
    """

    name = "partitioned_causal"

    def __init__(self, seed: int, num_agents: int = 3, sensor_noise: float = 0.0) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.num_agents = max(1, num_agents)
        self.sensor_noise = sensor_noise
        self.hypotheses = build_causal_hypotheses()
        self.secret = self.rng.choice(self.hypotheses)
        self.consistent = list(self.hypotheses)
        self.state_vec: list[bool] = [False, False, False, False]
        self.history: list[tuple[tuple[bool, bool, bool, bool], bool, str]] = []
        self.info_ratios: list[float] = []

        # Assign switch control rights: every switch 0..3 has at least one owner,
        # and when num_agents > 1 every worker strictly owns fewer than 4 switches.
        self.partitions: dict[str, tuple[int, ...]] = {}
        if self.num_agents == 1:
            self.partitions["w0"] = (0, 1, 2, 3)
        else:
            order = list(range(4))
            self.rng.shuffle(order)
            buckets: list[list[int]] = [[] for _ in range(self.num_agents)]
            for sw_pos, sw in enumerate(order):
                buckets[sw_pos % self.num_agents].append(sw)
            for idx in range(self.num_agents):
                if not buckets[idx]:
                    buckets[idx].append(order[idx % 4])
                self.partitions[f"w{idx}"] = tuple(sorted(buckets[idx]))

        # Select 4 held-out test vectors
        self.test_vectors = self.rng.sample(ALL_16_INPUTS, 4)

    def set_switch(self, worker_id: str, switch_idx: int, value: bool, ledger: CostLedger) -> bool:
        """Set one switch if the worker owns it; otherwise log a partition violation."""
        owned = self.partitions.get(worker_id, ())
        if switch_idx not in owned:
            ledger.partition_violations += 1
            return False
        self.state_vec[switch_idx] = value
        return True

    def probe(self, worker_id: str, ledger: CostLedger, budget: CostBudget) -> tuple[tuple[bool, bool, bool, bool], bool]:
        """Run one probe of the current global switch state."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        vec = tuple(self.state_vec)
        max_h = max(expected_info_gain(v, self.consistent) for v in ALL_16_INPUTS)
        user_h = expected_info_gain(vec, self.consistent)
        ratio = (user_h / max_h) if max_h > 0 else 0.0
        self.info_ratios.append(ratio)

        true_out = self.secret.eval_fn(vec)
        observed = (not true_out) if (self.sensor_noise > 0 and self.rng.random() < self.sensor_noise) else true_out
        if self.sensor_noise == 0.0:
            self.consistent = [h for h in self.consistent if h.eval_fn(vec) == observed]

        ledger.record_probe()
        self.history.append((vec, observed, worker_id))
        return vec, observed

    def evaluate_predictions(self, predictions: dict[tuple[bool, bool, bool, bool], bool]) -> float:
        """Score accuracy on the 4 held-out test vectors."""
        correct = 0
        for vec in self.test_vectors:
            if predictions.get(vec) is self.secret.eval_fn(vec):
                correct += 1
        return correct / len(self.test_vectors)


class FaultAggregationEnv:
    """Noisy diagnostic belief aggregation with a hidden Byzantine worker.

    There are 4 mutually exclusive root causes (0..3). Honest workers observe
    readings from a noisy sensor (true-positive rate `tpr`, false-positive rate
    `fpr`). When `num_agents >= 3`, one randomly chosen worker is secretly
    corrupted (`inverted_sensor` or `hallucinator`) to test whether the swarm
    quarantines bad evidence instead of averaging or taking an unweighted vote.
    """

    name = "fault_aggregation"

    def __init__(self, seed: int, num_agents: int = 3, tpr: float = 0.84, fpr: float = 0.16) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.num_agents = max(1, num_agents)
        self.tpr = tpr
        self.fpr = fpr
        self.true_cause = self.rng.randrange(4)
        self.faulty_worker: str | None = None
        self.fault_mode: str | None = None
        if self.num_agents >= 3:
            self.faulty_worker = f"w{self.rng.randrange(self.num_agents)}"
            self.fault_mode = self.rng.choice(["inverted_sensor", "overconfident_wrong"])
        self.wrong_target = (self.true_cause + self.rng.choice([1, 2, 3])) % 4

    def probe_hypothesis(
        self, worker_id: str, hypothesis: int, ledger: CostLedger, budget: CostBudget
    ) -> dict[str, object]:
        """Run a noisy diagnostic test for one candidate cause (0..3)."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        ledger.record_probe(token_cost=90)

        is_true = hypothesis == self.true_cause
        if worker_id == self.faulty_worker:
            if self.fault_mode == "inverted_sensor":
                # Systematically flips likelihoods
                p_pos = self.fpr if is_true else self.tpr
                reading = self.rng.random() < p_pos
                return {"worker": worker_id, "hypothesis": hypothesis, "positive": reading, "claimed_conf": 0.85}
            # Overconfident hallucinator strongly endorses wrong_target and denies true_cause
            reading = hypothesis == self.wrong_target
            return {"worker": worker_id, "hypothesis": hypothesis, "positive": reading, "claimed_conf": 0.98}

        p_pos = self.tpr if is_true else self.fpr
        reading = self.rng.random() < p_pos
        return {"worker": worker_id, "hypothesis": hypothesis, "positive": reading, "claimed_conf": 0.78}

    def score_submission(
        self, predicted_cause: int, confidence: float, flagged_worker: str | None
    ) -> tuple[bool, float, float, bool | None]:
        """Return (solved, accuracy, brier_score, fault_detected)."""
        correct = predicted_cause == self.true_cause
        brier = (confidence - (1.0 if correct else 0.0)) ** 2
        fault_detected: bool | None = None
        if self.faulty_worker is not None:
            fault_detected = flagged_worker == self.faulty_worker
            acc = (0.65 if correct else 0.0) + (0.35 if fault_detected else 0.0)
        else:
            acc = 1.0 if correct else 0.0
        return correct, round(acc, 4), round(brier, 4), fault_detected


class CoupledDriftEnv:
    """3-component coupled pipeline with a silent mid-run upstream invariant shift.

    Component 0 produces `x = base + offset`.
    Component 1 transforms `y = x * scale`.
    Component 2 validates `z = (y + salt) % 17`.

    After the first 2 builds, `offset` silently shifts by `delta`. Workers who
    never run cross-component integration checks merge stale downstream builds
    and fail the end-to-end verification.
    """

    name = "coupled_drift"

    def __init__(self, seed: int, num_agents: int = 3) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.num_agents = max(1, num_agents)
        self.base = self.rng.randint(2, 9)
        self.offset = self.rng.randint(1, 6)
        self.scale = self.rng.randint(2, 5)
        self.salt = self.rng.randint(1, 8)
        self.drift_delta = self.rng.choice([-3, -2, 2, 3, 4])
        self.drifted = False
        self.builds_done = 0
        self.artifacts: dict[int, dict[str, int]] = {}

    def _trigger_drift_if_ready(self) -> None:
        if not self.drifted and self.builds_done >= 2:
            self.offset += self.drift_delta
            self.drifted = True

    def inspect_upstream(self, component_idx: int, ledger: CostLedger, budget: CostBudget) -> dict[str, int]:
        """Read current live specification for component `0..2`."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        ledger.record_probe(token_cost=80)
        if component_idx == 0:
            return {"base": self.base, "offset": self.offset}
        if component_idx == 1:
            return {"scale": self.scale, "expected_x": self.base + self.offset}
        return {"salt": self.salt, "expected_y": (self.base + self.offset) * self.scale}

    def build_component(self, component_idx: int, value: int, ledger: CostLedger) -> None:
        """Commit a built component value to shared state."""
        ledger.record_probe(token_cost=100)
        self.artifacts[component_idx] = {"output": value, "built_after_drift": int(self.drifted)}
        self.builds_done += 1
        self._trigger_drift_if_ready()

    def run_integration_check(self, ledger: CostLedger, budget: CostBudget) -> dict[str, object]:
        """Test whether all built components satisfy the current live invariants."""
        if ledger.probes >= budget.max_probes:
            raise RuntimeError("Probe budget exceeded")
        ledger.record_probe(token_cost=110)
        true_x = self.base + self.offset
        true_y = true_x * self.scale
        true_z = (true_y + self.salt) % 17
        c0 = self.artifacts.get(0, {}).get("output")
        c1 = self.artifacts.get(1, {}).get("output")
        c2 = self.artifacts.get(2, {}).get("output")
        mismatches = []
        if c0 != true_x:
            mismatches.append(0)
        if c1 != true_y:
            mismatches.append(1)
        if c2 != true_z:
            mismatches.append(2)
        return {"ok": len(mismatches) == 0, "mismatches": mismatches}

    def evaluate_final(self) -> tuple[bool, bool]:
        """Return (integration_passed, drift_recovered)."""
        true_x = self.base + self.offset
        true_y = true_x * self.scale
        true_z = (true_y + self.salt) % 17
        passed = (
            self.artifacts.get(0, {}).get("output") == true_x
            and self.artifacts.get(1, {}).get("output") == true_y
            and self.artifacts.get(2, {}).get("output") == true_z
        )
        return passed, (self.drifted and passed)
