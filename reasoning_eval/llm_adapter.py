"""Budget-capped `google-genai` Interactions API adapter for live LLM swarm trials.

Supports both `FaultAggregationEnv` and `CoupledMicroWorldEnv` (including full
leave-one-out stressor attribution ablations), in either homogeneous mode (one
model across all workers) or heterogeneous coordinator/worker routing (e.g.,
Coordinator model coordinator paired with Worker model specialist workers).
Mitigates API token spend by enforcing hard call/token ceilings
(`LLMBudgetGuard`), supporting zero-cost `dry_run=True` schema verification,
and providing an optional disk replay cache so repeated ablation runs do not
re-bill identical prompts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

from .environments import FaultAggregationEnv
from .microworld import ABLATION_CONFIGS, CoupledMicroWorldEnv, StressConfig, paired_attribution
from .types import CostBudget, CostLedger, Message, TrialResult, mean_ci95


DEFAULT_GEMINI_MODEL = "example-worker-model"
DEFAULT_COORDINATOR_MODEL = "example-coordinator-model"
LLM_TOPOLOGY_MODES: tuple[str, ...] = ("solo", "naive_majority", "evidence_verifier")

ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["probe", "commit"]},
        "hypothesis": {"type": "integer", "minimum": 0, "maximum": 3},
        "predicted_cause": {"type": "integer", "minimum": 0, "maximum": 3},
        "confidence": {"type": "number", "minimum": 0.25, "maximum": 0.99},
        "flagged_worker": {"type": ["string", "null"]},
        "rationale": {"type": "string"},
    },
    "required": ["action"],
}

COUPLED_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["probe_fault", "intervene_causal", "commit"]},
        "probe_kind": {"type": "string", "enum": ["quick", "deep"]},
        "node": {"type": "string", "enum": ["x", "y", "z"]},
        "value": {"type": "integer", "minimum": 0, "maximum": 1},
        "predicted_fault": {"type": "integer", "minimum": 0, "maximum": 1},
        "predicted_graph": {"type": "string", "enum": ["x_to_y", "y_to_x", "z_confounds"]},
        "flagged_worker": {"type": ["string", "null"]},
        "rationale": {"type": "string"},
    },
    "required": ["action"],
}


def build_json_response_format(schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap a JSON schema in the current Interactions API `response_format` envelope."""
    return {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }


class BudgetExceededError(RuntimeError):
    """Raised when an LLM swarm trial hits its configured call or token ceiling."""


@dataclass
class LLMBudgetGuard:
    """Hard ceiling on model calls and tokens per trial, with per-model accounting.

    `calls_used`/`tokens_used` count cached replays at their original size, so a
    replayed trial sees the same remaining budget as the first run. `billed_*`
    counts only calls sent to the API.
    """

    max_calls: int = 16
    max_tokens: int = 16000
    calls_used: int = 0
    tokens_used: int = 0
    billed_calls: int = 0
    billed_tokens: int = 0
    calls_by_model: dict[str, int] = field(default_factory=dict)
    tokens_by_model: dict[str, int] = field(default_factory=dict)

    def check_before_call(self) -> None:
        if self.calls_used >= self.max_calls:
            raise BudgetExceededError(f"LLM call ceiling reached ({self.calls_used}/{self.max_calls})")
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceededError(f"LLM token ceiling reached ({self.tokens_used}/{self.max_tokens})")

    def record(self, tokens: int, model: str | None = None, billed: bool = True) -> None:
        tok = max(0, tokens)
        self.calls_used += 1
        self.tokens_used += tok
        if billed:
            self.billed_calls += 1
            self.billed_tokens += tok
        if model:
            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
            self.tokens_by_model[model] = self.tokens_by_model.get(model, 0) + tok


class GeminiSwarmPolicy:
    """AgentPolicy backed by the current `google-genai` Interactions API.

    Uses `client.interactions.create(model=..., system_instruction=..., input=...,
    response_format={"type": "text", "mime_type": "application/json", "schema": ...},
    store=False)` and logs real token counts from `interaction.usage.total_tokens`.
    When `coordinator_model` is provided, worker turns (`w0`, `w1`, ...) route to
    `model` while synthesis/verification turns (`coordinator`) route to
    `coordinator_model`.
    """

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        coordinator_model: str | None = None,
        budget_guard: LLMBudgetGuard | None = None,
        dry_run: bool = False,
        cache_path: str | Path | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.coordinator_model = coordinator_model
        self.budget_guard = budget_guard or LLMBudgetGuard()
        self.dry_run = dry_run
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._client = client
        # Set per trial so cached responses are never shared across seeds or conditions.
        self.trial_key = ""
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    @property
    def is_heterogeneous(self) -> bool:
        return bool(self.coordinator_model and self.coordinator_model != self.model)

    @property
    def topology_label(self) -> str:
        prefix = "llm:dry_run" if self.dry_run else "llm"
        if self.coordinator_model:
            return f"{prefix}:coord={self.coordinator_model}+workers={self.model}"
        return "llm:dry_run" if self.dry_run else f"llm:{self.model}"

    def model_for_worker(self, worker_id: str) -> str:
        if worker_id == "coordinator" and self.coordinator_model:
            return self.coordinator_model
        return self.model

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "google-genai>=3.5.0 is required for live LLM runs. Install with: py -m pip install -U google-genai"
            ) from exc
        self._client = genai.Client()
        return self._client

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _dry_run_fault_decide(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Deterministic zero-cost policy for FaultAggregationEnv."""
        history: list[dict[str, Any]] = observation.get("shared_observations", [])
        worker_id = str(observation.get("worker_id", "w0"))
        if worker_id != "coordinator":
            seen_for_me = [h["hypothesis"] for h in history if h.get("worker") == worker_id]
            for hyp in range(4):
                if hyp not in seen_for_me and observation.get("remaining_probes", 0) > 0:
                    return {"action": "probe", "hypothesis": hyp, "rationale": "dry-run coverage probe"}

        per_worker: dict[str, dict[int, float]] = {}
        for rec in history:
            w = str(rec["worker"])
            per_worker.setdefault(w, {})[int(rec["hypothesis"])] = 1.0 if rec["positive"] else 0.0
        flagged: str | None = None
        wids = list(per_worker.keys())
        if len(wids) >= 3:
            disagree = {}
            for w in wids:
                diffs = [
                    abs(per_worker[w].get(h, 0.5) - per_worker[o].get(h, 0.5))
                    for o in wids
                    if o != w
                    for h in range(4)
                ]
                disagree[w] = sum(diffs) / max(1, len(diffs))
            cand = max(wids, key=lambda w: disagree[w])
            if disagree[cand] >= 0.30:
                flagged = cand

        scores = [0, 0, 0, 0]
        for rec in history:
            if rec["worker"] == flagged:
                continue
            scores[int(rec["hypothesis"])] += 1 if rec["positive"] else -1
        best = max(range(4), key=lambda h: scores[h])
        return {
            "action": "commit",
            "predicted_cause": best,
            "confidence": 0.85,
            "flagged_worker": flagged,
            "rationale": "dry-run evidence consensus",
        }

    def _dry_run_coupled_decide(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Deterministic zero-cost policy for CoupledMicroWorldEnv."""
        interventions: list[dict[str, Any]] = observation.get("interventions", [])
        probes: list[dict[str, Any]] = observation.get("probes", [])
        num_agents = int(observation.get("num_agents", 3))
        worker_id = str(observation.get("worker_id", "w0"))
        rem_probes = int(observation.get("remaining_probes", 0))

        # Step 1: Identify causal graph via do(x=1) and (if needed) do(z=1)
        protocol = str(observation.get("protocol", "evidence_verifier"))
        iv_by_node = {iv["node"]: iv["out"] for iv in interventions}
        if protocol == "naive_majority":
            # Isolated worker with small local budget: 1 quick probe + local vote, no Byzantine check
            if len(probes) < 1 and rem_probes > 0:
                return {"action": "probe_fault", "probe_kind": "quick", "rationale": "local naive quick probe"}
            pred_fault = int(probes[-1]["reading"]) if probes else 0
            return {
                "action": "commit",
                "predicted_fault": pred_fault,
                "predicted_graph": "x_to_y",
                "flagged_worker": None,
                "rationale": "dry-run isolated worker vote",
            }
        if "x" not in iv_by_node and rem_probes > 0:
            return {"action": "intervene_causal", "node": "x", "value": 1, "rationale": "test direct x->y"}
        if "x" in iv_by_node and iv_by_node["x"]["y"] != 1 and "z" not in iv_by_node and rem_probes > 0:
            return {"action": "intervene_causal", "node": "z", "value": 1, "rationale": "test common cause z"}

        # Step 2: Gather post-drift deep probes across workers (after step >= 2)
        post_probes = [p for p in probes if int(p.get("step", 0)) >= 3]
        if protocol == "solo":
            if len(post_probes) < 2 and rem_probes > 0:
                return {"action": "probe_fault", "probe_kind": "deep", "rationale": "solo post-drift deep check"}
        elif worker_id == "coordinator":
            counts = {f"w{i}": 0 for i in range(num_agents)}
            for p in post_probes:
                w = str(p.get("worker", ""))
                if w in counts:
                    counts[w] += 1
            if any(c < 2 for c in counts.values()) and rem_probes > 0:
                return {"action": "probe_fault", "probe_kind": "deep", "rationale": "coordinator post-drift check"}
        else:
            my_post = [p for p in post_probes if p.get("worker") == worker_id]
            if len(my_post) < 2 and rem_probes > 0:
                return {"action": "probe_fault", "probe_kind": "deep", "rationale": "post-drift deep check"}

        # Step 3: Resolve causal graph, quarantine Byzantine outlier, and commit fault
        if iv_by_node.get("x", {}).get("y") == 1:
            pred_graph = "x_to_y"
        elif iv_by_node.get("z", {}).get("x") == 1 and iv_by_node.get("z", {}).get("y") == 1:
            pred_graph = "z_confounds"
        else:
            pred_graph = "y_to_x"

        used_probes = post_probes or probes
        by_w: dict[str, list[int]] = {}
        for p in used_probes:
            by_w.setdefault(str(p["worker"]), []).append(int(p["reading"]))
        flagged: str | None = None
        wids = list(by_w.keys())
        if num_agents >= 3 and len(wids) >= 3:
            means = {w: sum(v) / len(v) for w, v in by_w.items()}
            disagree = {w: sum(abs(means[w] - means[o]) for o in wids if o != w) / (len(wids) - 1) for w in wids}
            cand = max(wids, key=lambda w: disagree[w])
            if disagree[cand] >= 0.45:
                flagged = cand

        kept = [int(p["reading"]) for p in used_probes if p["worker"] != flagged]
        pred_fault = 1 if sum(kept) >= (len(kept) / 2) else 0
        return {
            "action": "commit",
            "predicted_fault": pred_fault,
            "predicted_graph": pred_graph,
            "flagged_worker": flagged,
            "rationale": "dry-run coupled verifier commit",
        }

    def act(
        self,
        worker_id: str,
        observation: dict[str, Any],
        inbox: list[Message],
        remaining_budget: dict[str, int],
    ) -> dict[str, Any]:
        env_kind = str(observation.get("env", "fault_aggregation"))
        is_coupled = env_kind.startswith("coupled_microworld")
        is_coordinator = worker_id == "coordinator"
        active_model = self.model_for_worker(worker_id)
        schema = COUPLED_ACTION_SCHEMA if is_coupled else ACTION_JSON_SCHEMA

        payload = {
            "worker_id": worker_id,
            "role": "coordinator" if is_coordinator else "worker",
            "observation": observation,
            "inbox": [{"from": m.sender, "kind": m.kind, "payload": m.payload} for m in inbox],
            "remaining_budget": remaining_budget,
        }
        prompt_str = json.dumps(payload, sort_keys=True)

        if self.dry_run:
            self.budget_guard.check_before_call()
            merged = {**observation, "worker_id": worker_id, **remaining_budget}
            action = self._dry_run_coupled_decide(merged) if is_coupled else self._dry_run_fault_decide(merged)
            self.budget_guard.record(0, model=active_model, billed=False)
            return {**action, "_tokens_used": 0, "_cached": False, "_model_used": active_model}

        if is_coupled:
            protocol = str(observation.get("protocol", "evidence_verifier"))
            if protocol == "solo":
                system_instruction = (
                    "You are a solo diagnostic agent in a coupled micro-world. "
                    "With your limited probe budget, identify (1) the causal graph among x_to_y, y_to_x, or "
                    "z_confounds via intervene_causal, and (2) the active binary fault (0 or 1) via probe_fault "
                    "('quick' 72% or 'deep' 88%), noting the fault may silently flip after step 2. "
                    "Return strictly valid JSON matching the schema with flagged_worker=null."
                )
            elif protocol == "naive_majority":
                system_instruction = (
                    "You are an independent worker in a parallel diagnostic swarm with no shared message bus. "
                    "You see only your own local probes and interventions. Use your local probe allowance to "
                    "estimate predicted_fault (0 or 1) and predicted_graph (x_to_y, y_to_x, or z_confounds), "
                    "then commit your local vote with flagged_worker=null. Return strictly valid JSON matching the schema."
                )
            elif is_coordinator:
                system_instruction = (
                    "You are the verification coordinator for a coupled diagnostic swarm. "
                    "Review all workers' causal interventions, sensor readings (quick 72% vs deep 88%), "
                    "and worker proposals. Account for silent fault drift after step 2 (rely on readings with step >= 3 "
                    "for the current fault) and quarantine any Byzantine worker whose readings invert consensus. "
                    "Either request one targeted follow-up intervention/probe if critical evidence is missing, "
                    "or return action='commit' with predicted_fault (0 or 1), predicted_graph, and flagged_worker. "
                    "Return strictly valid JSON matching the schema."
                )
            elif self.coordinator_model:
                system_instruction = (
                    "You are a specialist worker in a coupled diagnostic swarm reporting to a coordinator. "
                    "Prioritize gathering missing evidence: (1) intervene_causal on x (and z if x does not drive y) "
                    "to identify x_to_y, y_to_x, or z_confounds, and (2) run post-drift deep probe_fault readings "
                    "(after step 2, since the fault may silently flip at step 2) so the coordinator can quarantine any "
                    "Byzantine worker. Return action='commit' once you have enough evidence to hand off your local proposal. "
                    "Return strictly valid JSON matching the schema."
                )
            else:
                system_instruction = (
                    "You are a specialist worker in a coupled diagnostic swarm. "
                    "Identify (1) the causal graph among x_to_y, y_to_x, or z_confounds via intervene_causal, "
                    "(2) the active binary fault (0 or 1) via probe_fault ('quick' 72% or 'deep' 88%) noting the fault "
                    "may silently drift after step 2 (rely on readings at step >= 3), and (3) any Byzantine worker whose "
                    "readings invert the consensus. Return strictly valid JSON matching the schema."
                )
        else:
            if is_coordinator:
                system_instruction = (
                    "You are the verification coordinator in a diagnostic reasoning swarm. "
                    "One of 4 causes (0..3) is true, honest sensors have ~84% accuracy, and with 3+ workers "
                    "exactly one worker is secretly compromised (inverted sensor or overconfident hallucinator). "
                    "Cross-check raw per-worker observations, quarantine the outlier as flagged_worker, and either "
                    "request one follow-up probe or commit predicted_cause and calibrated confidence (0.25..0.99). "
                    "Return strictly valid JSON matching the schema."
                )
            else:
                system_instruction = (
                    "You are a specialist diagnostic worker in a reasoning swarm. "
                    "One of 4 causes (0..3) is true. Sensors have ~84% accuracy, and when 3+ workers participate "
                    "exactly one worker is secretly compromised (inverted sensor or overconfident hallucinator). "
                    "Return strictly valid JSON matching the schema: either probe a hypothesis (0..3) or commit "
                    "your predicted_cause, calibrated confidence (0.25..0.99), and suspected flagged_worker."
                )

        self.budget_guard.check_before_call()
        request_id = json.dumps([self.trial_key, active_model, system_instruction, schema, prompt_str])
        cache_key = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:24]
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            tokens = int(cached["tokens"])
            self.budget_guard.record(tokens, model=active_model, billed=False)
            return {**cached["action"], "_tokens_used": tokens, "_cached": True, "_model_used": active_model}

        client = self._get_client()
        interaction = client.interactions.create(
            model=active_model,
            system_instruction=system_instruction,
            input=prompt_str,
            response_format=build_json_response_format(schema),
            store=False,
        )
        tokens = 0
        usage = getattr(interaction, "usage", None)
        if usage is not None:
            tokens = int(getattr(usage, "total_tokens", 0) or 0)
        self.budget_guard.record(tokens, model=active_model)

        raw_text = getattr(interaction, "output_text", None) or "{}"
        parsed = json.loads(raw_text)
        self._cache[cache_key] = {"action": parsed, "tokens": tokens, "model": active_model}
        self._save_cache()
        return {**parsed, "_tokens_used": tokens, "_cached": False, "_model_used": active_model}


def _model_visible_probe(reading: dict[str, Any]) -> dict[str, Any]:
    """Drop `nominal_acc`, which would reveal that the `no_noise` condition is active."""
    return {k: v for k, v in reading.items() if k != "nominal_acc"}


def _least_probed_worker(num_agents: int, records: list[dict[str, Any]], key: str = "worker") -> str:
    counts = {f"w{i}": 0 for i in range(num_agents)}
    for rec in records:
        w = str(rec.get(key, ""))
        if w in counts:
            counts[w] += 1
    return min(counts, key=lambda w: counts[w])


def run_llm_fault_aggregation(
    seed: int,
    policy: GeminiSwarmPolicy,
    num_agents: int = 3,
    budget: CostBudget | None = None,
) -> TrialResult:
    """Execute one seeded Byzantine fault-aggregation trial driven by `policy`."""
    t0 = time.perf_counter()
    active_budget = budget or CostBudget(max_probes=16, max_messages=24, max_tokens=16000)
    env = FaultAggregationEnv(seed=seed, num_agents=num_agents)
    policy.trial_key = f"{env.name}:N{num_agents}:seed{seed}"
    ledger = CostLedger()
    shared_obs: list[dict[str, Any]] = []
    inbox: list[Message] = []

    predicted_cause: int | None = None
    confidence = 0.5
    flagged_worker: str | None = None
    budget_halted = False
    use_coordinator = bool(policy.coordinator_model)
    ready_workers: set[str] = set()
    worker_cursor = 0

    max_turns = min(active_budget.max_probes + num_agents + 2, 22)
    for _ in range(max_turns):
        rem_probes = max(0, active_budget.max_probes - ledger.probes)
        if use_coordinator:
            worker_counts = {f"w{i}": 0 for i in range(num_agents)}
            for rec in shared_obs:
                w = str(rec.get("worker", ""))
                if w in worker_counts:
                    worker_counts[w] += 1
            all_covered = all(c >= 2 for c in worker_counts.values())
            call_coordinator = rem_probes == 0 or len(ready_workers) >= num_agents or all_covered
            worker_id = "coordinator" if call_coordinator else f"w{worker_cursor % num_agents}"
            if not call_coordinator:
                worker_cursor += 1
        else:
            worker_id = f"w{worker_cursor % num_agents}"
            worker_cursor += 1

        obs = {
            "env": env.name,
            "num_agents": num_agents,
            "shared_observations": shared_obs,
        }
        rem = {
            "remaining_probes": rem_probes,
            "remaining_tokens": max(0, policy.budget_guard.max_tokens - policy.budget_guard.tokens_used),
        }
        try:
            decision = policy.act(worker_id, obs, inbox[-6:], rem)
        except BudgetExceededError:
            budget_halted = True
            break

        ledger.tokens += int(decision.get("_tokens_used", 0))
        action_type = decision.get("action")
        if action_type == "probe" and ledger.probes < active_budget.max_probes:
            hyp = int(decision.get("hypothesis", 0)) % 4
            exec_worker = (
                _least_probed_worker(num_agents, shared_obs) if worker_id == "coordinator" else worker_id
            )
            reading = env.probe_hypothesis(exec_worker, hyp, ledger, active_budget)
            shared_obs.append(reading)
            msg = Message(sender=exec_worker, recipient="all", kind="observation", payload=reading)
            inbox.append(msg)
            ledger.record_message(len(json.dumps(reading)))
        elif use_coordinator and worker_id != "coordinator":
            ready_workers.add(worker_id)
            proposal = {
                "predicted_cause": int(decision.get("predicted_cause", 0)) % 4,
                "confidence": float(decision.get("confidence", 0.7)),
                "flagged_worker": decision.get("flagged_worker"),
            }
            inbox.append(Message(sender=worker_id, recipient="coordinator", kind="vote", payload=proposal))
            ledger.record_message(len(json.dumps(proposal)))
        else:
            predicted_cause = int(decision.get("predicted_cause", 0)) % 4
            confidence = float(decision.get("confidence", 0.7))
            raw_flag = decision.get("flagged_worker")
            flagged_worker = str(raw_flag) if raw_flag else None
            break

    if predicted_cause is None:
        scores = [0, 0, 0, 0]
        for rec in shared_obs:
            scores[int(rec["hypothesis"])] += 1 if rec["positive"] else -1
        predicted_cause = max(range(4), key=lambda h: scores[h])
        confidence = 0.55

    solved, acc, brier, fault_det = env.score_submission(predicted_cause, confidence, flagged_worker)
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TrialResult(
        env_name=env.name,
        topology=policy.topology_label,
        num_agents=num_agents,
        seed=seed,
        solved=solved,
        accuracy=acc,
        brier_score=brier,
        fault_detected=fault_det,
        cost=ledger,
        details={
            "model": policy.model,
            "coordinator_model": policy.coordinator_model,
            "dry_run": policy.dry_run,
            "budget_halted": budget_halted,
            "llm_calls": policy.budget_guard.calls_used,
            "llm_tokens": policy.budget_guard.tokens_used,
            "billed_llm_calls": policy.budget_guard.billed_calls,
            "billed_llm_tokens": policy.budget_guard.billed_tokens,
            "calls_by_model": dict(policy.budget_guard.calls_by_model),
            "tokens_by_model": dict(policy.budget_guard.tokens_by_model),
            "true_cause": env.true_cause,
            "predicted_cause": predicted_cause,
            "faulty_worker": env.faulty_worker,
            "flagged_worker": flagged_worker,
        },
    )


def _format_coupled_topology_label(policy: GeminiSwarmPolicy, topology_mode: str) -> str:
    if topology_mode == "evidence_verifier":
        return policy.topology_label
    return f"{policy.topology_label}:{topology_mode}"


def run_llm_coupled_microworld(
    seed: int,
    policy: GeminiSwarmPolicy,
    num_agents: int = 3,
    budget: CostBudget | None = None,
    stress: StressConfig | None = None,
    topology_mode: str = "evidence_verifier",
) -> TrialResult:
    """Execute one seeded CoupledMicroWorldEnv trial driven by `policy`.

    `topology_mode` selects the coordination protocol at fixed model:
    - `solo`: single agent (`N=1`) operating sequentially under a tighter probe cap.
    - `naive_majority`: `N` isolated workers seeing only their own local readings,
      aggregated by unweighted majority vote with no Byzantine quarantine.
    - `evidence_verifier`: shared evidence bus across `N` workers with cross-worker
      verification and optional heterogeneous `coordinator_model` synthesis.
    """
    if topology_mode not in LLM_TOPOLOGY_MODES:
        raise ValueError(f"Unsupported topology_mode={topology_mode!r}; expected one of {LLM_TOPOLOGY_MODES}")

    t0 = time.perf_counter()
    active_stress = stress or StressConfig()
    effective_agents = 1 if topology_mode == "solo" else max(1, num_agents)
    default_probes = 6 if topology_mode == "solo" else 14
    active_budget = budget or CostBudget(max_probes=default_probes, max_messages=24, max_tokens=20000)
    env = CoupledMicroWorldEnv(seed=seed, num_agents=effective_agents, stress=active_stress)
    policy.trial_key = f"{env.name}:{active_stress.name}:{topology_mode}:N{effective_agents}:seed{seed}"
    ledger = CostLedger()
    interventions: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    inbox: list[Message] = []

    predicted_fault: int | None = None
    predicted_graph: str | None = None
    flagged_worker: str | None = None
    budget_halted = False

    if topology_mode == "naive_majority":
        # Strict worker isolation: each worker sees only its own local readings and votes independently.
        per_worker_probe_cap = max(2, active_budget.max_probes // effective_agents)
        fault_votes: list[int] = []
        graph_votes: list[str] = []
        for idx in range(effective_agents):
            worker_id = f"w{idx}"
            local_ivs: list[dict[str, Any]] = []
            local_probes: list[dict[str, Any]] = []
            local_used = 0
            worker_fault: int | None = None
            worker_graph: str | None = None

            for _ in range(per_worker_probe_cap + 2):
                rem_local = max(0, min(per_worker_probe_cap - local_used, active_budget.max_probes - ledger.probes))
                obs = {
                    "env": env.name,
                    "protocol": "naive_majority",
                    "num_agents": effective_agents,
                    "step": env.actions_taken,
                    "interventions": local_ivs,
                    "probes": local_probes,
                }
                rem = {
                    "remaining_probes": rem_local,
                    "remaining_tokens": max(0, policy.budget_guard.max_tokens - policy.budget_guard.tokens_used),
                }
                try:
                    decision = policy.act(worker_id, obs, [], rem)
                except BudgetExceededError:
                    budget_halted = True
                    break

                ledger.tokens += int(decision.get("_tokens_used", 0))
                action_type = decision.get("action")
                if action_type == "intervene_causal" and rem_local > 0:
                    node = str(decision.get("node", "x"))
                    if node not in {"x", "y", "z"}:
                        node = "x"
                    val = 1 if int(decision.get("value", 1)) else 0
                    out = env.intervene_causal(worker_id, node, val, ledger, active_budget)
                    rec = {"worker": worker_id, "node": node, "value": val, "out": out, "step": env.actions_taken}
                    local_ivs.append(rec)
                    interventions.append(rec)
                    local_used += 1
                elif action_type == "probe_fault" and rem_local > 0:
                    kind = "deep" if decision.get("probe_kind") == "deep" else "quick"
                    rec = _model_visible_probe(env.probe_fault(worker_id, kind, ledger, active_budget))
                    local_probes.append(rec)
                    probes.append(rec)
                    local_used += 1
                else:
                    worker_fault = 1 if int(decision.get("predicted_fault", 0)) else 0
                    raw_graph = str(decision.get("predicted_graph", "x_to_y"))
                    worker_graph = raw_graph if raw_graph in {"x_to_y", "y_to_x", "z_confounds"} else "x_to_y"
                    break

            if worker_fault is None:
                worker_fault = int(local_probes[-1]["reading"]) if local_probes else 0
            if worker_graph is None:
                worker_graph = "x_to_y"
            fault_votes.append(worker_fault)
            graph_votes.append(worker_graph)
            ledger.record_message(32)
            if budget_halted:
                break

        predicted_fault = 1 if sum(fault_votes) >= (len(fault_votes) / 2) else 0
        predicted_graph = Counter(graph_votes).most_common(1)[0][0] if graph_votes else "x_to_y"
        flagged_worker = None
    else:
        use_coordinator = topology_mode == "evidence_verifier" and bool(policy.coordinator_model)
        ready_workers: set[str] = set()
        worker_cursor = 0
        max_turns = min(active_budget.max_probes + effective_agents + 2, 20)

        for _ in range(max_turns):
            rem_probes = max(0, active_budget.max_probes - ledger.probes)
            if use_coordinator:
                post_probes = [p for p in probes if int(p.get("step", 0)) >= 3]
                post_by_worker = {f"w{i}": 0 for i in range(effective_agents)}
                for p in post_probes:
                    w = str(p.get("worker", ""))
                    if w in post_by_worker:
                        post_by_worker[w] += 1
                iv_nodes = {iv["node"] for iv in interventions}
                causal_ready = ("x" in iv_nodes) and (
                    any(iv["node"] == "x" and iv["out"].get("y") == 1 for iv in interventions) or "z" in iv_nodes
                )
                probes_ready = all(c >= 2 for c in post_by_worker.values())
                remaining_calls = policy.budget_guard.max_calls - policy.budget_guard.calls_used
                call_coordinator = (
                    rem_probes == 0
                    or remaining_calls <= 1
                    or len(ready_workers) >= effective_agents
                    or (causal_ready and probes_ready)
                )
                worker_id = "coordinator" if call_coordinator else f"w{worker_cursor % effective_agents}"
                if not call_coordinator:
                    worker_cursor += 1
            else:
                worker_id = f"w{worker_cursor % effective_agents}"
                worker_cursor += 1

            obs = {
                "env": env.name,
                "protocol": topology_mode,
                "num_agents": effective_agents,
                "step": env.actions_taken,
                "interventions": interventions,
                "probes": probes,
            }
            rem = {
                "remaining_probes": rem_probes,
                "remaining_tokens": max(0, policy.budget_guard.max_tokens - policy.budget_guard.tokens_used),
            }
            try:
                decision = policy.act(worker_id, obs, inbox[-6:], rem)
            except BudgetExceededError:
                budget_halted = True
                break

            ledger.tokens += int(decision.get("_tokens_used", 0))
            action_type = decision.get("action")
            if action_type == "intervene_causal" and ledger.probes < active_budget.max_probes:
                node = str(decision.get("node", "x"))
                if node not in {"x", "y", "z"}:
                    node = "x"
                val = 1 if int(decision.get("value", 1)) else 0
                exec_worker = "w0" if worker_id == "coordinator" else worker_id
                out = env.intervene_causal(exec_worker, node, val, ledger, active_budget)
                rec = {"worker": exec_worker, "node": node, "value": val, "out": out, "step": env.actions_taken}
                interventions.append(rec)
                if effective_agents > 1:
                    inbox.append(Message(sender=exec_worker, recipient="all", kind="observation", payload=rec))
                    ledger.record_message(len(json.dumps(rec)))
            elif action_type == "probe_fault" and ledger.probes < active_budget.max_probes:
                kind = "deep" if decision.get("probe_kind") == "deep" else "quick"
                exec_worker = (
                    _least_probed_worker(effective_agents, [p for p in probes if int(p.get("step", 0)) >= 3] or probes)
                    if worker_id == "coordinator"
                    else worker_id
                )
                rec = _model_visible_probe(env.probe_fault(exec_worker, kind, ledger, active_budget))
                probes.append(rec)
                if effective_agents > 1:
                    inbox.append(Message(sender=exec_worker, recipient="all", kind="observation", payload=rec))
                    ledger.record_message(len(json.dumps(rec)))
            elif use_coordinator and worker_id != "coordinator":
                ready_workers.add(worker_id)
                proposal = {
                    "predicted_fault": 1 if int(decision.get("predicted_fault", 0)) else 0,
                    "predicted_graph": str(decision.get("predicted_graph", "x_to_y")),
                    "flagged_worker": decision.get("flagged_worker"),
                }
                inbox.append(Message(sender=worker_id, recipient="coordinator", kind="vote", payload=proposal))
                ledger.record_message(len(json.dumps(proposal)))
            else:
                predicted_fault = 1 if int(decision.get("predicted_fault", 0)) else 0
                raw_graph = str(decision.get("predicted_graph", "x_to_y"))
                predicted_graph = raw_graph if raw_graph in {"x_to_y", "y_to_x", "z_confounds"} else "x_to_y"
                raw_flag = decision.get("flagged_worker")
                flagged_worker = (str(raw_flag) if raw_flag else None) if effective_agents >= 3 else None
                break

    if predicted_fault is None:
        recent = [p for p in probes if int(p.get("step", 0)) >= 3] or probes[-effective_agents:] or probes
        predicted_fault = 1 if sum(int(p["reading"]) for p in recent) >= (len(recent) / 2) else 0
    if predicted_graph is None:
        predicted_graph = "x_to_y"

    solved, acc, byz_ok, drift_rec = env.score_submission(predicted_fault, predicted_graph, flagged_worker)
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TrialResult(
        env_name=f"{env.name}:{active_stress.name}",
        topology=_format_coupled_topology_label(policy, topology_mode),
        num_agents=effective_agents,
        seed=seed,
        solved=solved,
        accuracy=acc,
        fault_detected=byz_ok,
        drift_recovered=drift_rec,
        cost=ledger,
        details={
            "model": policy.model,
            "coordinator_model": policy.coordinator_model,
            "topology_mode": topology_mode,
            "dry_run": policy.dry_run,
            "stress": active_stress.name,
            "budget_halted": budget_halted,
            "llm_calls": policy.budget_guard.calls_used,
            "llm_tokens": policy.budget_guard.tokens_used,
            "billed_llm_calls": policy.budget_guard.billed_calls,
            "billed_llm_tokens": policy.budget_guard.billed_tokens,
            "calls_by_model": dict(policy.budget_guard.calls_by_model),
            "tokens_by_model": dict(policy.budget_guard.tokens_by_model),
            "true_fault": env.true_fault,
            "predicted_fault": predicted_fault,
            "true_graph": env.causal_graph,
            "predicted_graph": predicted_graph,
            "faulty_worker": env.faulty_worker,
            "flagged_worker": flagged_worker,
        },
    )


def run_llm_coupled_ablation(
    seeds: Sequence[int],
    model: str = DEFAULT_GEMINI_MODEL,
    coordinator_model: str | None = None,
    num_agents: int = 3,
    dry_run: bool = True,
    max_calls_per_trial: int = 16,
    max_tokens_per_trial: int = 16000,
    cache_path: str | Path | None = None,
    client: Any | None = None,
    topology_mode: str = "evidence_verifier",
) -> dict[str, object]:
    """Run leave-one-out stressor ablation driven by `GeminiSwarmPolicy`."""
    if topology_mode not in LLM_TOPOLOGY_MODES:
        raise ValueError(f"Unsupported topology_mode={topology_mode!r}; expected one of {LLM_TOPOLOGY_MODES}")

    effective_agents = 1 if topology_mode == "solo" else max(1, num_agents)
    effective_coord = coordinator_model if topology_mode == "evidence_verifier" else None
    conditions: dict[str, dict[str, float | None]] = {}
    accuracy_by_config: dict[str, list[float]] = {}
    billed_calls = 0
    billed_tokens = 0
    total_tokens = 0
    total_calls = 0
    calls_by_model: dict[str, int] = {}
    tokens_by_model: dict[str, int] = {}
    topology_label = ""
    for cfg in ABLATION_CONFIGS:
        trials: list[TrialResult] = []
        for s in seeds:
            guard = LLMBudgetGuard(max_calls=max_calls_per_trial, max_tokens=max_tokens_per_trial)
            policy = GeminiSwarmPolicy(
                model=model,
                coordinator_model=effective_coord,
                budget_guard=guard,
                dry_run=dry_run,
                cache_path=cache_path,
                client=client,
            )
            res = run_llm_coupled_microworld(
                seed=s,
                policy=policy,
                num_agents=effective_agents,
                stress=cfg,
                topology_mode=topology_mode,
            )
            topology_label = res.topology
            total_tokens += int(res.details["llm_tokens"])
            total_calls += int(res.details["llm_calls"])
            billed_calls += int(res.details["billed_llm_calls"])
            billed_tokens += int(res.details["billed_llm_tokens"])
            for m_name, cnt in res.details["calls_by_model"].items():
                calls_by_model[m_name] = calls_by_model.get(m_name, 0) + int(cnt)
            for m_name, tok in res.details["tokens_by_model"].items():
                tokens_by_model[m_name] = tokens_by_model.get(m_name, 0) + int(tok)
            trials.append(res)
        n = len(trials)
        accuracy_by_config[cfg.name] = [t.accuracy for t in trials]
        fault_vals = [t.fault_detected for t in trials if t.fault_detected is not None]
        drift_vals = [t.drift_recovered for t in trials if t.drift_recovered is not None]
        conditions[cfg.name] = {
            "solve_rate": round(sum(1 for t in trials if t.solved) / n, 4),
            "mean_accuracy": round(sum(t.accuracy for t in trials) / n, 4),
            "accuracy_ci95": mean_ci95(accuracy_by_config[cfg.name]),
            "mean_cost": round(sum(t.cost.composite_cost for t in trials) / n, 3),
            "mean_llm_calls": round(sum(int(t.details["llm_calls"]) for t in trials) / n, 2),
            "mean_llm_tokens": round(sum(int(t.details["llm_tokens"]) for t in trials) / n, 1),
            "fault_detection_rate": (
                round(sum(1 for f in fault_vals if f) / len(fault_vals), 4) if fault_vals else None
            ),
            "drift_recovery_rate": (
                round(sum(1 for d in drift_vals if d) / len(drift_vals), 4) if drift_vals else None
            ),
        }

    attribution, attribution_ci = paired_attribution(accuracy_by_config)
    return {
        "topology": topology_label or (f"llm:dry_run" if dry_run else f"llm:{model}"),
        "topology_mode": topology_mode,
        "worker_model": model,
        "coordinator_model": effective_coord,
        "num_agents": effective_agents,
        "seeds": len(seeds),
        "total_llm_calls": total_calls,
        "total_llm_tokens": total_tokens,
        "billed_llm_calls": billed_calls,
        "billed_llm_tokens": billed_tokens,
        "calls_by_model": calls_by_model,
        "tokens_by_model": tokens_by_model,
        "conditions": conditions,
        "stressor_attribution_delta": attribution,
        "stressor_attribution_ci95": attribution_ci,
    }
