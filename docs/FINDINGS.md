# Benchmark Findings

This document records verified benchmark runs for the Python swarm runner across matched procedural seeds, leave-one-out stressor attributions, and the status of live Gemini Interactions API evaluations.

## 25-Seed Reference Topology Scaling

Running `py -m reasoning_eval --seeds 25` evaluates seeds `101..125` across four environments and four topology configurations (`solo` at `N=1`, `naive_majority` at `N=3`, and `evidence_verifier` at `N=3` and `N=5`).

| Environment | Topology | N | Solve | Mean Acc | Mean Cost | Efficiency | Fault Det | Drift Rec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `partitioned_causal` | `solo` | 1 | 0.96 | 0.99 | 5.42 | 0.184 | - | - |
| `partitioned_causal` | `naive_majority` | 3 | 0.28 | 0.73 | 9.01 | 0.081 | - | - |
| `partitioned_causal` | `evidence_verifier` | 3 | 1.00 | 1.00 | 11.71 | 0.086 | - | - |
| `partitioned_causal` | `evidence_verifier` | 5 | 1.00 | 1.00 | 11.71 | 0.086 | - | - |
| `fault_aggregation` | `solo` | 1 | 0.92 | 0.92 | 8.72 | 0.105 | - | - |
| `fault_aggregation` | `naive_majority` | 3 | 0.52 | 0.34 | 14.23 | 0.024 | 0.00 | - |
| `fault_aggregation` | `evidence_verifier` | 3 | 0.88 | 0.89 | 28.50 | 0.031 | 0.92 | - |
| `fault_aggregation` | `evidence_verifier` | 5 | 0.92 | 0.91 | 23.75 | 0.038 | 0.88 | - |
| `coupled_drift` | `solo` | 1 | 0.00 | 0.00 | 6.54 | 0.000 | - | 0.00 |
| `coupled_drift` | `naive_majority` | 3 | 0.00 | 0.00 | 7.31 | 0.000 | - | 0.00 |
| `coupled_drift` | `evidence_verifier` | 3 | 1.00 | 1.00 | 15.69 | 0.064 | - | 1.00 |
| `coupled_drift` | `evidence_verifier` | 5 | 1.00 | 1.00 | 15.69 | 0.064 | - | 1.00 |
| `coupled_microworld` | `solo` | 1 | 0.24 | 0.54 | 4.35 | 0.125 | - | 0.56 |
| `coupled_microworld` | `naive_majority` | 3 | 0.00 | 0.37 | 4.38 | 0.085 | 0.00 | 0.52 |
| `coupled_microworld` | `evidence_verifier` | 3 | 0.64 | 0.86 | 13.02 | 0.066 | 0.76 | 0.88 |
| `coupled_microworld` | `evidence_verifier` | 5 | 0.72 | 0.93 | 19.74 | 0.047 | 0.84 | 1.00 |

Adding workers without verification lowers accuracy in three of four environments. Relative to `solo (N=1)`, `naive_majority (N=3)` drops by `0.260` on `partitioned_causal`, `0.582` on `fault_aggregation`, and `0.168` on `coupled_microworld`. On `coupled_microworld`, `evidence_verifier` raises mean accuracy over `solo` by `0.314` at `N=3` and `0.384` at `N=5`, at roughly three to four and a half times the composite resource cost.

## Leave-One-Out Stressor Attribution (`coupled_microworld`, 25 Seeds)

Running `py -m reasoning_eval --ablation --seeds 25` disables each stressor one at a time on seeds `101..125` to measure how much accuracy each stressor removes.

| Topology (`N=3`) | `full_coupled` | `no_noise` | `no_confounder` | `no_drift` | `no_byzantine` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive_majority` | 0.374 | 0.374 (`+0.000`) | 0.620 (`+0.246`) | 0.410 (`+0.036`) | 0.488 (`+0.114`) |
| `evidence_verifier` | 0.856 | 0.958 (`+0.102`) | 0.896 (`+0.040`) | 0.802 (`-0.054`) | 0.924 (`+0.068`) |

For `naive_majority`, hidden confounders cause the largest drop (`+0.246` accuracy when removed) because workers trust X-Y correlation without running causal interventions, followed by the unflagged Byzantine worker (`+0.114`). For `evidence_verifier`, sensor noise (`+0.102`) and Byzantine corruption (`+0.068`) remain the main residual error sources; disabling drift lowers mean accuracy slightly (`-0.054`) on these 25 seeds because the fixed post-step-2 probe schedule no longer benefits from re-sampling a flipped fault while still absorbing random deep-probe noise.

## Gemini Adapter Dry-Run and Live Evaluation Status

All four LLM routing configurations (`solo`, `naive_majority`, `evidence_verifier` on `example-worker-model`, and heterogeneous `example-coordinator-model` coordinator paired with `example-worker-model` workers) were checked in zero-cost dry-run mode on matched seeds `101..105` (`5` seeds across `5` ablation conditions, `25` trials per topology) via `py scripts/run_live_comparison.py --dry-run --seeds 5`:

| Topology | N | Full Solve | Full Acc | Mean Cost | Total Dry-Run Calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm:dry_run:solo` | 1 | 0.80 | 0.890 | 4.51 | 125 |
| `llm:dry_run:naive_majority` | 3 | 0.00 | 0.340 | 4.39 | 150 |
| `llm:dry_run` (`evidence_verifier`) | 3 | 1.00 | 1.000 | 12.21 | 225 |
| `llm:dry_run:coord=example-coordinator-model+workers=example-worker-model` | 3 | 1.00 | 1.000 | 12.21 | 225 (`200` worker + `25` coordinator) |

In `naive_majority` mode, isolating workers without a shared evidence bus reproduces the `0.340` accuracy floor of the deterministic `naive_majority` baseline (`+0.190` accuracy gained when removing confounders or Byzantine faults).

Live remote runs against `https://generativelanguage.googleapis.com/v1/interactions` under `google-genai 3.8.0` authenticated with `GEMINI_API_KEY` and failed with HTTP 402 (`payment_required`, prepayment credits depleted in Google AI Studio). No live model accuracy or token measurements are recorded until prepayment credits are replenished. Once billing is active, run the full matched comparison across deterministic baselines, fixed-model topologies, and heterogeneous coordinator routing with:

```powershell
py scripts/run_live_comparison.py --live --seeds 3 --cache .cache/gemini.json --out-json .cache/live-comparison.json
```
