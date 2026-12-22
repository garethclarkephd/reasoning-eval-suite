"""Dual-track solo and multi-agent swarm reasoning benchmark harness."""

from .debrief import analyze_telemetry, debrief_file, format_debrief
from .environments import CoupledDriftEnv, FaultAggregationEnv, PartitionedCausalEnv
from .llm_adapter import (
    ACTION_JSON_SCHEMA,
    COUPLED_ACTION_SCHEMA,
    DEFAULT_GEMINI_MODEL,
    BudgetExceededError,
    GeminiSwarmPolicy,
    LLMBudgetGuard,
    run_llm_coupled_ablation,
    run_llm_coupled_microworld,
    run_llm_fault_aggregation,
)
from .microworld import (
    ABLATION_CONFIGS,
    CoupledMicroWorldEnv,
    StressConfig,
    format_ablation_table,
    run_coupled_ablation,
    run_coupled_microworld,
)
from .runner import run_benchmark
from .types import (
    AgentPolicy,
    CostBudget,
    CostLedger,
    Message,
    ScalingReport,
    TopologySummary,
    TrialResult,
)

__all__ = [
    "ABLATION_CONFIGS",
    "AgentPolicy",
    "BudgetExceededError",
    "CostBudget",
    "CostLedger",
    "CoupledDriftEnv",
    "CoupledMicroWorldEnv",
    "DEFAULT_GEMINI_MODEL",
    "FaultAggregationEnv",
    "GeminiSwarmPolicy",
    "LLMBudgetGuard",
    "Message",
    "PartitionedCausalEnv",
    "ScalingReport",
    "StressConfig",
    "TopologySummary",
    "TrialResult",
    "analyze_telemetry",
    "debrief_file",
    "format_ablation_table",
    "format_debrief",
    "run_benchmark",
    "run_coupled_ablation",
    "run_coupled_microworld",
    "run_llm_fault_aggregation",
]
