# Contributing to `reasoning-eval-suite`

Thank you for reporting defects, proposing ablations, or improving documentation.

## Ground Rules

- **Verify before claiming.** Every benchmark result change must cite the exact command, seed range, and commit hash that produced it.
- **Replace superseded figures openly.** If a bug changes a published table, replace the affected numbers in `docs/FINDINGS.md` and record the defect, regression test, and before/after values rather than leaving stale tables beside new ones.
- **Keep scripted and live-model results separated.** Do not commit API keys, raw cached responses containing secrets, or unapproved/unreleased model names.
- **State unequal budgets and shortcuts.** If a policy uses more probes, messages, or exposed fields than its baseline, document that confound directly beside the metric.

## Local Setup & Checks

Prerequisites: Python 3.10+ and `pytest`.

```powershell
py -m pytest -v
py -m reasoning_eval --seeds 200
py -m reasoning_eval --llm-dry-run --ablation --llm-topology all --seeds 5
```

Every fix to environment logic, RNG handling, partitions, ablations, or caching should include a targeted regression test in `tests/test_swarm_harness.py`.

## Pull Requests

1. Open an issue first for changes to scoring, stressor toggles, or environment contracts (so comparisons across seeds remain interpretable).
2. Keep PRs focused: one defect fix, test addition, or doc update per PR.
3. Include the exact `pytest` output and any metric delta in the PR description.

## Licences

By contributing, you agree that code is licensed under the [MIT License](LICENSE) and documentation/findings under [CC BY 4.0](LICENSE-DOCS).
