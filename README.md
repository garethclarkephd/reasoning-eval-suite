# Reasoning & Swarm Evaluation Suite

A dual-track procedural benchmark for measuring reasoning across individual humans, single AI agents, and multi-agent teams. It pairs a zero-backend nine-module browser sandbox (`web/index.html`) with a deterministic Python runner (`reasoning_eval/`) that enforces information partitions, injects faulty ("Byzantine") workers, and attributes coupled failures through leave-one-out ablations.

![Visual abstract](docs/figures/visual-abstract.svg)

**[Open interactive visual abstract →](https://garethclarkephd.github.io/garethclarkephd/visuals/reasoning-eval-suite/interactive.html)**

## Background

Evaluating reasoning in large language models (LLMs) and multi-agent systems runs into two persistent problems. Static benchmarks can be memorised during pretraining, blurring pattern recall with online adaptation, while single-agent benchmarks hide the failure modes that emerge when several agents hold partial observations, exchange messages, and vote on a decision. Recent work shows that multi-agent debate and voting frequently fail to beat simpler single-agent baselines at matched compute ([Zhang et al., 2025](https://arxiv.org/abs/2502.08788); [Choi et al., 2025](https://arxiv.org/abs/2508.17536)), can lose accuracy over rounds through sycophancy or persuasive errors ([Wynn et al., 2025](https://arxiv.org/abs/2509.05396)), and scale unevenly across task structures ([Kim et al., 2025/2026](https://arxiv.org/abs/2512.08296)).

Borrowing terminology from distributed systems ([Lamport, Shostak & Pease, 1982](https://doi.org/10.1145/357172.357176)), a "Byzantine" worker here emits arbitrarily misleading reports—either an inverted sensor reading or an overconfident wrong claim.

## Motivation

Adding workers to a problem is often assumed to average out individual errors. Under partial visibility, correlated noise, silent mid-run rule changes, or even one faulty member, naive majority voting amplifies confident mistakes and merges stale assumptions. This repository tests single-agent and multi-agent policies side by side on identical 32-bit procedural seeds, tracks probe, message, and token costs alongside accuracy, and reports a multi-axis profile rather than a single compressed score.

## Testable Hypotheses

1. **Unverified scale hurts accuracy.** Across partitioned discovery, faulty-worker aggregation, and coupled noisy environments, `naive_majority (N=3)` will score below `solo (N=1)` whenever workers cannot cross-check raw evidence.
2. **Evidence-gated verification recovers accuracy at measurable cost.** Sharing raw probe tuples, weighting updates by likelihood ratio, and cross-checking outlier claims (`evidence_verifier`) will outperform both `solo` and `naive_majority`, while consuming substantially more probes and composite cost.
3. **Stressor attribution separates failure modes.** Leave-one-out ablations on identical seeds will expose different dominant bottlenecks for `naive_majority` (hidden confounders) versus `evidence_verifier` (sensor noise and faulty workers).

## Falsification Strategy

- **Matched-seed ablations:** Every stressor toggle (`no_noise`, `no_confounder`, `no_drift`, `no_byzantine`) runs on the exact same seeded problem instance as `full_coupled`, using independent random streams so switching off one stressor cannot shift the draw for another.
- **Regression tests for harness defects:** Earlier 25-seed tables were discarded and replaced after four harness defects (clamping bug, RNG stream shift, prompt leaks, and cache reuse) were caught and covered by `pytest` regression tests.
- **Proper scoring and explicit nulls:** Calibration tasks penalise overconfident guessing via the Brier score ([Brier, 1950](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2)). When a baseline advantage comes partly from unequal probe budgets (as in the current scripted `coupled_microworld` runs), that confound is stated directly in [docs/FINDINGS.md](docs/FINDINGS.md) rather than claimed as pure coordination gain.
- **External drift guard:** As noted in [SPEC.md](SPEC.md), synthetic profiles should periodically be checked against unseen real-world engineering outcomes to catch Goodhart drift ([Strathern, 1997](https://doi.org/10.1002/(SICI)1234-981X(199707)5:3<305::AID-EURO184>3.0.CO;2-4)).

## Methodology

The suite aligns two tracks around canonical calibration thresholds (`ceiling >= 95`, `floor <= 25`, `bias_tolerance = 0.08`):

1. **Browser sandbox (`web/index.html`):** Nine procedurally generated modules covering visual rule induction, silent rule-shift sorting, active boolean black-box discovery (scored by Shannon information-gain ratio; Shannon, 1948), BFS-verified planning, epistemic calibration ([Brier, 1950](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2)), causal confounders with interventions (Pearl, 2009), noisy Bayesian diagnosis, zero-shot compositional transfer, and a playable Swarm Coordinator console. Includes a 2-minute Express Pilot and an in-browser debrief panel.
2. **Headless Python swarm runner (`reasoning_eval/`):** Four seeded environments—`partitioned_causal` (information partitions across workers), `fault_aggregation` (one hidden Byzantine worker), `coupled_drift` (silent mid-run upstream schema shift), and `coupled_microworld` (all four stressors combined with leave-one-out toggles)—evaluated with unified cost accounting (`probes`, `messages`, `tokens`, `wall_ms`). Reference policies are `solo (N=1)`, `naive_majority (N=3)`, and `evidence_verifier (N=3, 5)`. A budget-capped `google-genai` adapter (`llm_adapter.py`) supports zero-cost `--llm-dry-run` checks and disk replay caching.

**Scope boundaries:** Automated sandboxes do not measure multi-day working-memory coherence, zero-prompt problem finding, embodied physical or social grounding, or contested normative trade-offs without ground-truth payoffs.

## Results (Scripted Reference Policies, 2,000 Seeds)

Seventeen `pytest` tests pass, and all browser generators pass a 30-seed check. On `seeds 101..2100` (with replicate `10001..12000` within `0.01` on `coupled_microworld`), verified in [docs/FINDINGS.md](docs/FINDINGS.md) (commit `8a94a9f`, 24 Dec 2026):

| Environment | `solo` (N=1) | `naive_majority` (N=3) | `evidence_verifier` (N=3) | `evidence_verifier` (N=5) |
| --- | :---: | :---: | :---: | :---: |
| `partitioned_causal` | 0.99 (cost 5.47) | 0.79 (cost 9.01) | 1.00 (cost 11.93) | 1.00 (cost 11.93) |
| `fault_aggregation` | 0.84 (cost 8.72) | 0.34 (cost 14.23; 0.00 fault det.) | 0.86 (cost 28.50; 0.87 fault det.) | 0.86 (cost 23.75; 0.78 fault det.) |
| `coupled_drift` | 0.00 (cost 6.54) | 0.00 (cost 7.31) | 1.00 (cost 15.69; 1.00 drift rec.) | 1.00 (cost 15.69; 1.00 drift rec.) |
| `coupled_microworld` | 0.50 (cost 4.35) | 0.33 (cost 4.38; 0.00 fault det.) | 0.85 (cost 13.10; 0.75 fault det.) | 0.95 (cost 19.82; 0.81 fault det.) |

- **Accuracy drops under `naive_majority (N=3)` vs `solo (N=1)`:** `−0.199` on `partitioned_causal`, `−0.499` on `fault_aggregation`, and `−0.175` on `coupled_microworld`.
- **Leave-one-out attribution (`coupled_microworld`, N=3):** Removing hidden confounders raises `naive_majority` by `+0.237 ± 0.007`. For `evidence_verifier`, sensor noise (`+0.147 ± 0.011`) and the Byzantine worker (`+0.118 ± 0.011`) dominate residual error.
- **22 December 2026 correction:** Four harness defects affected earlier 25-seed tables. Once random streams were matched across 2,000 seeds, the `naive_majority` Byzantine gain moved from `+0.114` to **`+0.014 ± 0.011`**.
- **Known limits:** Probe budgets are not yet equal across reference policies (`solo` uses 4 probes vs higher budgets for `evidence_verifier`). `no_byzantine` trials omit worker-ID weight from scoring. `fault_aggregation` exposes a `claimed_conf` field that separates honest from compromised workers; live runs on that environment should wait until it is removed. **No live-model results are published in this release.**

## Next Steps

- Equalise total probe budgets across `solo`, `naive_majority`, and `evidence_verifier` (and across live model modes) to separate extra evidence from coordination.
- Remove the `claimed_conf` shortcut in `fault_aggregation` and normalise scoring weights across `no_byzantine` and Byzantine conditions.
- Run budget-capped multi-family comparisons once probe budgets are equalised and model naming is cleared.
- Add partial-trust and colluding two-fault Byzantine regimes to test quorum failure thresholds.
- Collect small human baseline cohorts on the browser Express Pilot.

## Quick Start

Prerequisites: Python 3.10+ (`pytest` for tests; optional `google-genai>=3.5.0` and `GEMINI_API_KEY` for live runs). Open `web/index.html` directly in any modern browser for the interactive sandbox.

```powershell
py -m pytest -v
py -m reasoning_eval --seeds 2000
py -m reasoning_eval --ablation --seeds 2000
py -m reasoning_eval --llm-dry-run --ablation --llm-topology all --seeds 5
py -m reasoning_eval --debrief .\pilot-telemetry.json
```

## Repository Layout

- `SPEC.md` — Taxonomy, environment schemas, fault-injection protocols, and validation limits.
- `docs/FINDINGS.md` — Verified 2,000-seed tables, leave-one-out attributions, and the 22 December 2026 correction.
- `docs/figures/visual-abstract.svg` — Static visual abstract.
- `scripts/run_live_comparison.py` — Matched-seed comparison runner for reference vs live LLM swarms.
- `web/index.html` — Self-contained nine-module browser sandbox and debrief panel.
- `reasoning_eval/` — Environments (`environments.py`, `microworld.py`), reference policies (`topologies.py`), runner (`runner.py`), LLM adapter (`llm_adapter.py`), and debrief CLI (`debrief.py`).
- `tests/test_swarm_harness.py` — Regression tests for partitions, determinism, ablations, mock LLM routing, and debriefs.

## References

- Zhang, H. et al. (2025). *Stop Overvaluing Multi-Agent Debate*. [`arXiv:2502.08788`](https://arxiv.org/abs/2502.08788)
- Choi, H. K., Zhu, X. & Li, Y. (2025). *Debate or Vote*. [`arXiv:2508.17536`](https://arxiv.org/abs/2508.17536)
- Wynn, A., Satija, H. & Hadfield, G. (2025). *Talk Isn't Always Cheap*. [`arXiv:2509.05396`](https://arxiv.org/abs/2509.05396)
- Kim, Y. et al. (2025/2026). *Towards a Science of Scaling Agent Systems*. [`arXiv:2512.08296`](https://arxiv.org/abs/2512.08296)
- Brier, G. W. (1950). *Verification of Forecasts Expressed in Terms of Probability*. *Monthly Weather Review* 78(1):1–3. [`doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2)
- Lamport, L., Shostak, R. & Pease, M. (1982). *The Byzantine Generals Problem*. *ACM TOPLAS* 4(3):382–401. [`doi:10.1145/357172.357176`](https://doi.org/10.1145/357172.357176)
- Pearl, J. (2009). *Causality* (2nd ed.). Cambridge University Press. ISBN `978-0-521-89560-6`.
- Shannon, C. E. (1948). *A Mathematical Theory of Communication*. *Bell Syst. Tech. J.* 27(3):379–423, 623–656.
- Strathern, M. (1997). *'Improving ratings': audit in the British University system*. *European Review* 5(3):305–321. [`doi:10.1002/(SICI)1234-981X(199707)5:3<305::AID-EURO184>3.0.CO;2-4`](https://doi.org/10.1002/(SICI)1234-981X(199707)5:3<305::AID-EURO184>3.0.CO;2-4)

## Licence

Code is licensed under the [MIT License](LICENSE); documentation and findings are licensed under [CC BY 4.0](LICENSE-DOCS).
