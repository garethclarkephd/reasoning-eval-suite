"""Run a matched-seed comparison of reference topologies and Gemini swarm policies.

Executes `solo (N=1)`, `naive_majority (N=3)`, `evidence_verifier (N=3)`,
homogeneous `example-worker-model`, and heterogeneous `example-coordinator-model` coordinator
plus `example-worker-model` workers on identical coupled micro-world seeds.

Usage (PowerShell):
    py scripts/run_live_comparison.py --dry-run --seeds 3
    py scripts/run_live_comparison.py --live --seeds 3 --cache .cache/gemini.json --out-json .cache/live-comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reasoning_eval.llm_adapter import (
    DEFAULT_COORDINATOR_MODEL,
    DEFAULT_GEMINI_MODEL,
    run_llm_coupled_ablation,
)
from reasoning_eval.microworld import run_coupled_ablation


def format_comparison_markdown(reports: list[dict[str, Any]], seeds: list[int]) -> str:
    lines = [
        f"Matched-seed coupled micro-world comparison (seeds {seeds[0]}..{seeds[-1]}, N={len(seeds)}):",
        "",
        "| Topology | Agents | Full Solve | Full Acc | Mean Cost | Noise Delta | Confounder Delta | Drift Delta | Byzantine Delta | LLM Calls | LLM Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def pm(text: str, ci: float | None) -> str:
        return text + (f" (+/-{ci:.3f})" if ci is not None else "")

    for rep in reports:
        full = rep["conditions"]["full_coupled"]
        cis = rep["stressor_attribution_ci95"]
        attr = {k: pm(f"{v:+.3f}", cis[k]) for k, v in rep["stressor_attribution_delta"].items()}
        calls = rep.get("total_llm_calls", "-")
        tokens = rep.get("total_llm_tokens", "-")
        lines.append(
            f"| `{rep['topology']}` | {rep['num_agents']} | {full['solve_rate']:.2f} | "
            f"{pm(format(full['mean_accuracy'], '.3f'), full['accuracy_ci95'])} | {full['mean_cost']:.2f} | "
            f"{attr['noise']} | {attr['confounder']} | "
            f"{attr['drift']} | {attr['byzantine']} | {calls} | {tokens} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched-seed reference vs. Gemini swarm comparison.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of matched seeds (default: 3).")
    parser.add_argument("--start-seed", type=int, default=101, help="Starting seed integer (default: 101).")
    parser.add_argument("--live", action="store_true", help="Call live Gemini Interactions API (default is --dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-cost dry-run verification (default).")
    parser.add_argument("--worker-model", default=DEFAULT_GEMINI_MODEL, help=f"Worker model (default: {DEFAULT_GEMINI_MODEL}).")
    parser.add_argument(
        "--coordinator-model",
        default=DEFAULT_COORDINATOR_MODEL,
        help=f"Coordinator model for heterogeneous run (default: {DEFAULT_COORDINATOR_MODEL}).",
    )
    parser.add_argument("--max-llm-calls", type=int, default=16, help="Hard call cap per trial (default: 16).")
    parser.add_argument("--max-llm-tokens", type=int, default=16000, help="Hard token cap per trial (default: 16000).")
    parser.add_argument("--cache", default=".cache/gemini.json", help="Replay cache path (default: .cache/gemini.json).")
    parser.add_argument("--out-json", default=None, help="Optional path to write full JSON output.")
    args = parser.parse_args()

    dry_run = not args.live
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))

    reports: list[dict[str, Any]] = [
        run_coupled_ablation(seeds=seeds, topology="solo", num_agents=1),
        run_coupled_ablation(seeds=seeds, topology="naive_majority", num_agents=3),
        run_coupled_ablation(seeds=seeds, topology="evidence_verifier", num_agents=3),
        run_llm_coupled_ablation(
            seeds=seeds,
            model=args.worker_model,
            coordinator_model=None,
            num_agents=1,
            dry_run=dry_run,
            max_calls_per_trial=args.max_llm_calls,
            max_tokens_per_trial=args.max_llm_tokens,
            cache_path=args.cache,
            topology_mode="solo",
        ),
        run_llm_coupled_ablation(
            seeds=seeds,
            model=args.worker_model,
            coordinator_model=None,
            num_agents=3,
            dry_run=dry_run,
            max_calls_per_trial=args.max_llm_calls,
            max_tokens_per_trial=args.max_llm_tokens,
            cache_path=args.cache,
            topology_mode="naive_majority",
        ),
        run_llm_coupled_ablation(
            seeds=seeds,
            model=args.worker_model,
            coordinator_model=None,
            num_agents=3,
            dry_run=dry_run,
            max_calls_per_trial=args.max_llm_calls,
            max_tokens_per_trial=args.max_llm_tokens,
            cache_path=args.cache,
            topology_mode="evidence_verifier",
        ),
        run_llm_coupled_ablation(
            seeds=seeds,
            model=args.worker_model,
            coordinator_model=args.coordinator_model,
            num_agents=3,
            dry_run=dry_run,
            max_calls_per_trial=args.max_llm_calls,
            max_tokens_per_trial=args.max_llm_tokens,
            cache_path=args.cache,
            topology_mode="evidence_verifier",
        ),
    ]

    print(format_comparison_markdown(reports, seeds))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"seeds": seeds, "dry_run": dry_run, "reports": reports}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
