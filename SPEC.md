# Reasoning & Swarm Evaluation Suite — Specification

This specification defines a dual-track benchmark for measuring reasoning across individual humans, single AI agents, and multi-agent swarms. It pairs an interactive browser sandbox (`web/index.html`) with a deterministic, seeded Python swarm harness (`reasoning_eval/`).

## 1. Design Principles

Every environment in the suite enforces five measurement constraints:

1. **Minimal universal priors**: Tasks use spatial grids, boolean circuits, causal graphs, probabilities, and constrained state transitions rather than cultural trivia or domain jargon.
2. **Fresh procedural generation**: Every run derives its rules, confounders, sensor noise parameters, obstacles, and injected faults from a 32-bit PRNG seed, preventing static memorization.
3. **Efficiency and cost accounting**: Performance is scored jointly with information cost—examples requested, probes run, moves spent, inter-agent messages sent, and simulated token budgets.
4. **Epistemic humility**: Tasks include genuinely underdetermined states, noisy readings, and corrupted worker reports so overconfident extrapolation is penalized through proper scoring rules (Brier calibration and abstention accuracy).
5. **Multi-axis profiling**: Results report a behavioral capability profile and scaling curves (`N=1` vs. `N=3` vs. `N=5`) instead of collapsing distinct cognitive operations into one scalar number.

## 2. Capability Taxonomy and Dissociations

The suite targets nine dissociable reasoning axes across solo and collective operation:

| Axis | Track | Cognitive / System Demand | Primary Telemetry |
| --- | --- | --- | --- |
| 1. Fluid Abstraction | Solo Core | Induce unseen 5×5 spatial laws from 2 examples | Adaptive tier reached, exact match, 3rd-example requests |
| 2. Adaptive Flexibility | Solo Core | Detect and switch after silent mid-task rule shifts | Trials per shift, perseverative error count |
| 3. Active Discovery | Solo Core | Collapse a 30-rule causal space via live tests | Shannon info-gain ratio vs. Bayesian optimal, redundant probes |
| 4. Strategic Planning | Solo Core | Reach BFS-verified sliding-probe targets | Path length vs. BFS par, total attempts, resets |
| 5. Epistemic Calibration | Solo Core | Distinguish determinable from underdetermined logic | Brier score, calibration bias, trap recognition rate |
| 6. Causal Confounders | Extended Solo | Separate direct cause from hidden common cause using limited interventions | Intervention precision, counterfactual accuracy |
| 7. Noisy Bayesian Diagnosis | Extended Solo | Update probabilities from imperfect paid sensors and stop at the right threshold | Net expected value, posterior accuracy, over/under-testing |
| 8. Compositional Transfer | Extended Solo | Learn two rules in separate tasks and compose them zero-shot | Zero-shot composition accuracy, rule-order fidelity |
| 9. Swarm Coordination | Swarm Track | Partitioned discovery, belief aggregation, and Byzantine fault containment | System accuracy, fault identification, scaling ratio (`N=k` / `N=1`), cost per solved seed |

## 3. Swarm Harness Architecture (`reasoning_eval/`)

Evaluating an agentic swarm requires enforcing constraints that a single shared prompt cannot represent. The Python harness evaluates a composed system `(agent policy + coordination protocol + memory/handoff structure)` across three procedural swarm benchmarks:

### 3.1 Partitioned Causal Discovery (`partitioned_causal`)
A 4-variable causal system contains one true causal mechanism (2 active variables, 2 decoys) plus an optional hidden confounder and sensor noise. Observations and intervention rights are partitioned strictly across `N` workers:
- Worker `i` can only toggle its assigned subset of inputs and inspect its assigned sensor channel.
- No individual worker can identify the rule alone.
- Workers exchange bounded messages through a shared message bus; every probe and message deducts from a unified cost budget.

### 3.2 Byzantine Fault-Injected Belief Aggregation (`fault_aggregation`)
Workers independently probe a noisy hidden hypothesis. Exactly one worker is secretly assigned a Byzantine fault (either an inverted sensor channel or an overconfident hallucination bias reporting 95% confidence on a wrong claim).
- The swarm must both infer the true ground-truth state and quarantine/identify the faulty worker by cross-checking reproducible evidence instead of defaulting to unweighted majority vote.

### 3.3 Coupled Decomposition Under Silent Drift (`coupled_drift`)
A 3-module shared constraint system links Module A's output schema to Module B and Module C. Mid-run, an upstream invariant silently shifts.
- Measures whether the swarm detects the invalidation, propagates the update across workers, and passes final integration verification without merging stale assumptions.

### 3.4 Coupled Micro-World with Leave-One-Out Attribution (`coupled_microworld`)
Combines all four stressors—paid noisy sensors, causal confounding (`x_to_y` vs. `y_to_x` vs. `z_confounds`), silent mid-run fault drift, and a hidden Byzantine worker—inside a single environment loop (`reasoning_eval/microworld.py`). Each stressor is independently toggleable via `StressConfig`, and `py -m reasoning_eval --ablation` runs matched leave-one-out ablations (`full_coupled`, `no_noise`, `no_confounder`, `no_drift`, `no_byzantine`) to attribute marginal accuracy loss to each stressor.

### 3.5 Budget-Capped Live LLM Adapter & Telemetry Debrief
- `reasoning_eval/llm_adapter.py` wraps the `google-genai` Interactions API (`client.interactions.create(..., response_format=..., store=False)`) for both `FaultAggregationEnv` (`ACTION_JSON_SCHEMA`) and `CoupledMicroWorldEnv` (`COUPLED_ACTION_SCHEMA`, including full leave-one-out attribution via `py -m reasoning_eval --llm-live --ablation`). Hard call and token ceilings (`LLMBudgetGuard`), zero-cost `--llm-dry-run` verification, and an optional disk replay cache (`--cache`) keep token spend strictly bounded.
- `reasoning_eval/debrief.py` (`py -m reasoning_eval --debrief <telemetry.json>`) and the in-browser debrief panel in `web/index.html` share canonical calibration thresholds (`ceiling >= 95`, `floor <= 25`, `bias_tolerance = 0.08`) to flag difficulty drift and strategy patterns consistently across CLI and browser tracks. The browser sandbox includes an Express 2-Minute Pilot track (one round each of Causal Confounders, Noisy Bayes, order-sensitive Transfer, and Swarm Coordinator) for rapid calibration runs.

## 4. Ablation and Scaling Protocol

Every swarm evaluation runs matched procedural seeds across at least three configurations:
1. **Solo baseline (`N=1`)**: One agent given sequential access to all channels under the same total probe budget (isolates whether parallelism and specialization actually help). The `coupled_microworld` implementations do not meet this yet: solo runs use fewer probes than swarm runs (see Known Limits in `docs/FINDINGS.md`).
2. **Naive majority swarm (`N=3`, `N=5`)**: Independent workers voting without cross-verification or evidence weighting (demonstrates failure modes under Byzantine faults and partition gaps).
3. **Evidence-weighted verifier swarm (`N=3`, `N=5`)**: Workers share raw probe tuples, weight updates by likelihood ratio, and cross-verify outlier claims before committing.

Pluggable adapters accept any real LLM or external agent callback implementing `AgentPolicy.act(observation, inbox, budget) -> Action`, keeping the harness model-agnostic while shipping deterministic reference policies for fast regression testing.

## 5. Known Boundaries and External Validation

Even combining all nine automated axes, a closed sandbox cannot prove permanent sufficiency on its own. Four reasoning demands remain outside automated procedural scoring: multi-day working-memory coherence, zero-prompt problem finding, embodied physical/social grounding, and contested normative tradeoffs with no ground-truth payoff function.

To guard against Goodhart drift, periodic external validation should compare suite profiles against unseen real-world engineering, research, and decision outcomes. Any axis whose score rises while external decision quality stays flat should be retired or regenerated with new structural invariants.
