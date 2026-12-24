"""Core data types, cost accounting, and pluggable agent protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Protocol, Sequence


def mean_ci95(values: Sequence[float]) -> float | None:
    """Half-width of the normal-approximation 95% interval on the mean (None below 2 values)."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return round(1.96 * math.sqrt(variance / n), 4)


@dataclass(frozen=True)
class CostBudget:
    """Unified resource limits applied to a single evaluation trial."""

    max_probes: int = 28
    max_messages: int = 32
    max_tokens: int = 12000


@dataclass
class CostLedger:
    """Tracks every billable resource consumed by a solo agent or swarm."""

    probes: int = 0
    messages: int = 0
    tokens: int = 0
    wall_ms: float = 0.0
    partition_violations: int = 0

    def record_probe(self, token_cost: int = 120) -> None:
        self.probes += 1
        self.tokens += token_cost

    def record_message(self, payload_chars: int) -> None:
        self.messages += 1
        # Rough deterministic token proxy (~4 chars/token + framing overhead)
        self.tokens += 24 + max(1, payload_chars // 4)

    @property
    def composite_cost(self) -> float:
        """Normalized resource units for cost-adjusted efficiency comparisons."""
        return round(self.probes * 1.0 + self.messages * 0.35 + self.tokens / 1000.0, 3)


@dataclass(frozen=True)
class Message:
    """Structured inter-agent message transmitted over the swarm bus."""

    sender: str
    recipient: str  # worker id or "all"
    kind: str  # "observation" | "hypothesis" | "challenge" | "invalidation" | "vote"
    payload: dict[str, Any]


@dataclass
class TrialResult:
    """Outcome and behavioral telemetry for one seeded trial."""

    env_name: str
    topology: str
    num_agents: int
    seed: int
    solved: bool
    accuracy: float  # 0.0 .. 1.0
    brier_score: float | None = None
    fault_detected: bool | None = None
    drift_recovered: bool | None = None
    info_gain_ratio: float | None = None
    cost: CostLedger = field(default_factory=CostLedger)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def efficiency(self) -> float:
        """Accuracy per unit of composite cost (higher is better)."""
        return round(self.accuracy / max(1.0, self.cost.composite_cost), 4)


@dataclass
class TopologySummary:
    """Aggregated performance of one topology across a suite of matched seeds."""

    env_name: str
    topology: str
    num_agents: int
    trials: int
    solve_rate: float
    mean_accuracy: float
    mean_cost: float
    mean_efficiency: float
    fault_detection_rate: float | None = None
    drift_recovery_rate: float | None = None
    mean_brier: float | None = None
    accuracy_ci95: float | None = None


@dataclass
class ScalingReport:
    """Cross-topology comparison highlighting scaling gains vs. solo baselines."""

    seeds: list[int]
    summaries: list[TopologySummary]
    scaling_deltas: dict[str, dict[str, float]] = field(default_factory=dict)


class AgentPolicy(Protocol):
    """Minimal interface for plugging real LLM or custom agents into the harness."""

    def act(
        self,
        worker_id: str,
        observation: dict[str, Any],
        inbox: list[Message],
        remaining_budget: dict[str, int],
    ) -> dict[str, Any]:
        """Return an action dict such as {'type': 'probe', ...} or {'type': 'commit', ...}."""
        ...
