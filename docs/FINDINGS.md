# Benchmark Findings

This document records verified benchmark runs for the Python swarm runner across matched procedural seeds, leave-one-out stressor attributions, and dry-run checks of the Gemini adapter.

## 2,000-Seed Reference Topology Scaling

Running `py -m reasoning_eval --seeds 2000` evaluates seeds `101..2100` across four environments and four topology configurations (`solo` at `N=1`, `naive_majority` at `N=3`, and `evidence_verifier` at `N=3` and `N=5`). The interval column is the 95% half-width on mean accuracy.

| Environment | Topology | N | Solve | Mean Acc | 95% +/- | Mean Cost | Efficiency | Fault Det | Drift Rec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `partitioned_causal` | `solo` | 1 | 0.97 | 0.99 | 0.002 | 5.47 | 0.182 | - | - |
| `partitioned_causal` | `naive_majority` | 3 | 0.39 | 0.79 | 0.009 | 9.01 | 0.088 | - | - |
| `partitioned_causal` | `evidence_verifier` | 3 | 1.00 | 1.00 | 0.000 | 11.93 | 0.085 | - | - |
| `partitioned_causal` | `evidence_verifier` | 5 | 1.00 | 1.00 | 0.000 | 11.93 | 0.085 | - | - |
| `fault_aggregation` | `solo` | 1 | 0.84 | 0.84 | 0.016 | 8.72 | 0.096 | - | - |
| `fault_aggregation` | `naive_majority` | 3 | 0.53 | 0.34 | 0.014 | 14.23 | 0.024 | 0.00 | - |
| `fault_aggregation` | `evidence_verifier` | 3 | 0.85 | 0.86 | 0.015 | 28.50 | 0.030 | 0.87 | - |
| `fault_aggregation` | `evidence_verifier` | 5 | 0.90 | 0.86 | 0.013 | 23.75 | 0.036 | 0.78 | - |
| `coupled_drift` | `solo` | 1 | 0.00 | 0.00 | 0.000 | 6.54 | 0.000 | - | 0.00 |
| `coupled_drift` | `naive_majority` | 3 | 0.00 | 0.00 | 0.000 | 7.31 | 0.000 | - | 0.00 |
| `coupled_drift` | `evidence_verifier` | 3 | 1.00 | 1.00 | 0.000 | 15.69 | 0.064 | - | 1.00 |
| `coupled_drift` | `evidence_verifier` | 5 | 1.00 | 1.00 | 0.000 | 15.69 | 0.064 | - | 1.00 |
| `coupled_microworld` | `solo` | 1 | 0.24 | 0.50 | 0.015 | 4.35 | 0.115 | - | 0.38 |
| `coupled_microworld` | `naive_majority` | 3 | 0.00 | 0.33 | 0.012 | 4.38 | 0.074 | 0.00 | 0.47 |
| `coupled_microworld` | `evidence_verifier` | 3 | 0.74 | 0.85 | 0.011 | 13.10 | 0.065 | 0.75 | 0.78 |
| `coupled_microworld` | `evidence_verifier` | 5 | 0.81 | 0.95 | 0.006 | 19.82 | 0.048 | 0.81 | 0.97 |

Adding workers without verification lowers accuracy in three of four environments. Relative to `solo (N=1)`, `naive_majority (N=3)` drops by `0.199` on `partitioned_causal`, `0.499` on `fault_aggregation`, and `0.175` on `coupled_microworld`. On `coupled_microworld`, `evidence_verifier` raises mean accuracy over `solo` by `0.352` at `N=3` and `0.447` at `N=5`, at roughly three to four and a half times the composite resource cost. A second block of 2,000 seeds (`10001..12000`) gives `coupled_microworld` accuracies within `0.01` of these.

## Leave-One-Out Stressor Attribution (`coupled_microworld`, 2,000 Seeds)

Running `py -m reasoning_eval --ablation --seeds 2000` disables each stressor one at a time on seeds `101..2100`. Each cell gives accuracy, then the paired gain over `full_coupled` with its 95% half-width.

| Topology (`N=3`) | `full_coupled` | `no_noise` | `no_confounder` | `no_drift` | `no_byzantine` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive_majority` | 0.326 | 0.407 (`+0.082` +/- 0.010) | 0.564 (`+0.237` +/- 0.007) | 0.403 (`+0.077` +/- 0.013) | 0.340 (`+0.014` +/- 0.011) |
| `evidence_verifier` | 0.853 | 1.000 (`+0.147` +/- 0.011) | 0.853 (`+0.000` +/- 0.000) | 0.855 (`+0.002` +/- 0.006) | 0.971 (`+0.118` +/- 0.011) |

For `naive_majority`, hidden confounders cause the largest loss because workers trust X-Y correlation and run no interventions. For `evidence_verifier`, sensor noise and the Byzantine worker account for the residual error. Its two interventions always identify the causal graph and its deep probes all run after the drift step, so removing either of those stressors changes nothing measurable.

## Correction, 22 December 2026

Tables published before this date used 25 seeds and a harness with four defects, all now covered by tests:

- In the `y_to_x` graph, clamping Z returned the same X and Y values as in `z_confounds`, so `evidence_verifier` misread every `y_to_x` seed. On seeds `1..2000` that harness scored 0.74, against the published 25-seed figure of 0.86.
- Switching off the confounder or the Byzantine worker shifted the seeded random stream, so those conditions were not matched to `full_coupled`. The earlier `naive_majority` Byzantine gain of `+0.114` is `+0.014` once matched.
- Gemini prompts named the active ablation condition and exposed the noise-free sensor accuracy.
- The replay cache billed identical reruns again and shared responses between seeds.

## Known Limits

- `solo` and the swarms do not have equal probe budgets. On `coupled_microworld` the reference `solo` policy uses 4 probes and the Gemini `solo` mode is capped at 6, against 14 for the Gemini swarm modes. Part of the swarm gain is therefore extra evidence rather than coordination.
- `no_byzantine` trials are scored on fault and graph only (0.55 and 0.45), while the other swarm conditions also score worker identification (0.45, 0.35, and 0.20). The Byzantine gain mixes that change with the effect of the worker.
- In `fault_aggregation`, each reading carries a `claimed_conf` value that is different for honest and compromised workers. A model could identify the compromised worker from that field alone, so live results on this environment should wait until it is changed.

## Gemini Adapter Dry-Run Checks

All four LLM routing configurations (`solo`, `naive_majority`, `evidence_verifier` on `example-worker-model`, and heterogeneous `example-coordinator-model` coordinator paired with `example-worker-model` workers) were checked in zero-cost dry-run mode on matched seeds `101..105` (`5` seeds across `5` ablation conditions, `25` trials per topology) via `py scripts/run_live_comparison.py --dry-run --seeds 5`:

| Topology | N | Full Solve | Full Acc | Mean Cost | Total Dry-Run Calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm:dry_run:solo` | 1 | 0.80 | 0.890 | 4.51 | 125 |
| `llm:dry_run:naive_majority` | 3 | 0.00 | 0.340 | 4.39 | 150 |
| `llm:dry_run` (`evidence_verifier`) | 3 | 1.00 | 1.000 | 12.18 | 225 |
| `llm:dry_run:coord=example-coordinator-model+workers=example-worker-model` | 3 | 1.00 | 1.000 | 12.18 | 225 (`200` worker + `25` coordinator) |

In `naive_majority` mode, isolating workers without a shared evidence bus reproduces the `0.340` accuracy of the deterministic `naive_majority` baseline on the same five seeds. These rows check routing and call counts; five seeds are too few to compare topologies.

This release reports scripted reference policies and zero-cost dry runs only. It contains no live-model accuracy, token or cost results. The command below runs the live comparison with your own key and model names. At three seeds it is a cost and format check, too small to compare topologies:

```powershell
py scripts/run_live_comparison.py --live --seeds 3 --cache .cache/gemini.json --out-json .cache/live-comparison.json
```
