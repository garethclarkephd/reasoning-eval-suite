# Reasoning & Swarm Evaluation Suite

A dual-track procedural benchmark for measuring reasoning across individual humans, single AI agents, and multi-agent swarms. It combines a zero-backend nine-module browser sandbox with a deterministic Python runner that enforces information partitions, injects Byzantine worker faults, and attributes coupled failures through leave-one-out ablations.

## Motivation

Static exams conflate memorized knowledge with adaptability, and single-agent tests miss the failure modes that appear when multiple agents coordinate under partial visibility. A lone model can score near ceiling on deterministic pattern puzzles while failing on hidden confounders, noisy Bayesian updates, or overconfident guessing. When agents work in swarms, new coordination bottlenecks dominate: naive majority voting amplifies confident errors from a single corrupted worker, and unverified parallel merges propagate stale assumptions after an upstream rule shifts.

This repository tests both layers under identical procedural seeds. Every task draws fresh rules, directed dependency graphs, obstacle layouts, and fault assignments from a 32-bit seed, scores accuracy jointly with resource cost, and reports a multi-axis behavioral profile instead of a single compressed number.

## Current Status and Verified Findings

The project is an active prototype with seventeen passing `pytest` tests and a 30-seed verification pass across all browser module generators. Running 2,000 matched seeds across the Python reference topologies produced three separations:

- On partitioned rule discovery (`partitioned_causal`), the solo baseline reached 0.99 accuracy at 5.47 composite cost, `naive_majority (N=3)` dropped to 0.79 accuracy, and `evidence_verifier (N=3)` reached 1.00 accuracy at 11.93 cost.
- On Byzantine fault aggregation (`fault_aggregation`), one corrupted worker reduced `naive_majority (N=3)` to 0.34 accuracy with 0.00 fault detection, while `evidence_verifier` detected 78 to 87 percent of corrupted workers and held 0.86 accuracy.
- On the coupled micro-world (`coupled_microworld`) combining noisy paid sensors, hidden confounders, silent mid-run drift, and a Byzantine worker, `solo (N=1)` scored 0.50 accuracy, `naive_majority (N=3)` fell to 0.33, and `evidence_verifier` scaled from 0.85 at `N=3` to 0.95 at `N=5` with 97 percent drift recovery. Leave-one-out ablations attributed the largest `naive_majority` loss to hidden confounders (+0.237 accuracy when removed), while `evidence_verifier` lost most to sensor noise (+0.147) and the Byzantine worker (+0.118).

These figures replace earlier 25-seed results that were affected by harness defects. The correction and the remaining limits, including unequal probe budgets between solo and swarm runs, are recorded in `docs/FINDINGS.md`.

Full benchmark tables and dry-run routing checks are in [docs/FINDINGS.md](docs/FINDINGS.md). Environment schemas and measurement boundaries are documented in [SPEC.md](SPEC.md).

## Architecture and Scope Boundaries

The suite contains two aligned tracks sharing canonical calibration thresholds (`ceiling >= 95`, `floor <= 25`, `bias_tolerance = 0.08`):

1. **Interactive browser sandbox (`web/index.html`)**: Nine procedurally generated modules spanning fluid visual rule induction, silent rule-shift sorting, active boolean black-box discovery, BFS-verified sliding-probe planning, epistemic calibration, confounders with interventions, noisy Bayesian diagnosis, zero-shot compositional transfer, and a playable Swarm Coordinator console. Selectable tracks include a 2-minute Express Pilot and an in-browser Behavioral Debrief panel.
2. **Headless Python swarm package (`reasoning_eval/`)**: Four seeded swarm environments (`partitioned_causal`, `fault_aggregation`, `coupled_drift`, `coupled_microworld`), unified cost accounting (`probes`, `messages`, `tokens`, `wall_ms`), reference topologies (`solo`, `naive_majority`, `evidence_verifier`), a telemetry debrief CLI (`--debrief`), and a budget-capped `google-genai` Interactions API adapter (`llm_adapter.py`) with dry-run mode and disk replay caching.

Automated sandboxes have explicit limits. This suite does not measure multi-day working-memory coherence, zero-prompt problem finding, embodied physical or social grounding, or contested normative tradeoffs without ground-truth payoffs.

## Quick Start and Reproducibility

Prerequisites: Python 3.10+ (`pytest` for tests; optional `google-genai>=3.5.0` and `GEMINI_API_KEY` for live LLM runs). The browser sandbox runs directly from disk by opening `web/index.html` in any modern browser.

```powershell
# Run the unit and integration test suite
py -m pytest -v

# Run 2,000 matched seeds across all four swarm environments (a few seconds)
py -m reasoning_eval --seeds 2000

# Run leave-one-out stressor attribution ablations on the coupled micro-world
py -m reasoning_eval --ablation --seeds 2000

# Verify fixed-model topologies and heterogeneous Gemini routing at zero API cost
py -m reasoning_eval --llm-dry-run --ablation --llm-topology all --seeds 5
py -m reasoning_eval --llm-dry-run --ablation --coordinator-model example-coordinator-model --seeds 5

# Run a budget-capped live Worker model coupled ablation with disk caching
py -m reasoning_eval --llm-live --ablation --llm-model example-worker-model --max-llm-calls 16 --cache .cache/gemini.json --seeds 3

# Run the full matched-seed reference vs. live Gemini comparison (homogeneous + heterogeneous)
py scripts/run_live_comparison.py --live --seeds 3 --cache .cache/gemini.json --out-json .cache/live-comparison.json

# Analyze Telemetry JSON copied from web/index.html
py -m reasoning_eval --debrief .\pilot-telemetry.json
```

Live Gemini runs enforce hard per-trial call and token ceilings via `LLMBudgetGuard` and store cached prompt/action pairs locally under `.cache/` (git-ignored).

## Repository Layout

- `SPEC.md` — Formal taxonomy, environment schemas, fault-injection protocols, and validation limits.
- `docs/FINDINGS.md` — Verified 2,000-seed scaling tables, leave-one-out attributions, and the 22 December 2026 correction.
- `scripts/run_live_comparison.py` — Matched-seed runner comparing reference topologies with homogeneous and heterogeneous Gemini swarms.
- `web/index.html` — Self-contained nine-module browser sandbox with track picker and in-browser debrief.
- `reasoning_eval/environments.py` — Partitioned rule discovery, Byzantine fault aggregation, and coupled drift environments.
- `reasoning_eval/microworld.py` — Coupled four-stressor micro-world and leave-one-out attribution runner.
- `reasoning_eval/topologies.py` — Deterministic reference policies (`solo`, `naive_majority`, `evidence_verifier`).
- `reasoning_eval/llm_adapter.py` — Budget-capped `google-genai` Interactions API adapter with dry-run, caching, and heterogeneous coordinator/worker routing.
- `reasoning_eval/debrief.py` — CLI analyzer for browser sandbox Telemetry JSON.
- `reasoning_eval/runner.py` — Matched-seed benchmark runner and scaling-delta table formatter.
- `tests/test_swarm_harness.py` — Verification suite covering partitions, determinism, ablations, mock LLM routing, and debriefs.

## Licence

Dual-licensed: code is licensed under the [MIT License](LICENSE), and documentation/findings are licensed under [CC BY 4.0](LICENSE-DOCS).
