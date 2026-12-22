"""CLI entrypoint for scaling runs, coupled ablations, LLM adapter runs, and pilot debriefs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from .debrief import analyze_telemetry, format_debrief
from .llm_adapter import (
    DEFAULT_GEMINI_MODEL,
    LLM_TOPOLOGY_MODES,
    GeminiSwarmPolicy,
    LLMBudgetGuard,
    run_llm_coupled_ablation,
    run_llm_fault_aggregation,
)
from .microworld import format_ablation_table, run_coupled_ablation
from .runner import format_report_table, report_to_json, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Reasoning & Swarm Evaluation Suite CLI.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of matched procedural seeds.")
    parser.add_argument("--start-seed", type=int, default=101, help="Starting seed integer.")
    parser.add_argument("--ablation", action="store_true", help="Run coupled micro-world leave-one-out stressor ablation.")
    parser.add_argument("--llm-dry-run", action="store_true", help="Run zero-cost dry-run verification of the Gemini swarm adapter.")
    parser.add_argument("--llm-live", action="store_true", help="Run live budget-capped Gemini swarm trials (requires GEMINI_API_KEY).")
    parser.add_argument("--llm-model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini worker/default model name (default: {DEFAULT_GEMINI_MODEL}).")
    parser.add_argument(
        "--coordinator-model",
        default=None,
        help="Optional stronger Gemini coordinator model for heterogeneous routing (e.g. example-coordinator-model).",
    )
    parser.add_argument(
        "--llm-topology",
        choices=list(LLM_TOPOLOGY_MODES) + ["all"],
        default="evidence_verifier",
        help="Coordination protocol for LLM coupled ablations: solo, naive_majority, evidence_verifier, or all.",
    )
    parser.add_argument("--max-llm-calls", type=int, default=16, help="Hard call ceiling per LLM trial.")
    parser.add_argument("--max-llm-tokens", type=int, default=16000, help="Hard token ceiling per LLM trial.")
    parser.add_argument("--cache", default=None, help="Optional JSON replay cache path for LLM runs.")
    parser.add_argument("--debrief", default=None, help="Path to browser sandbox Telemetry JSON file (or '-' for stdin).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    if args.debrief is not None:
        raw = sys.stdin.read() if args.debrief == "-" else open(args.debrief, encoding="utf-8").read()
        summary = analyze_telemetry(json.loads(raw))
        print(json.dumps(summary, indent=2) if args.json else format_debrief(summary))
        return

    seeds = list(range(args.start_seed, args.start_seed + args.seeds))

    if (args.llm_dry_run or args.llm_live) and args.ablation:
        modes = list(LLM_TOPOLOGY_MODES) if args.llm_topology == "all" else [args.llm_topology]
        reports = [
            run_llm_coupled_ablation(
                seeds=seeds[: max(1, min(args.seeds, 10))],
                model=args.llm_model,
                coordinator_model=args.coordinator_model,
                num_agents=3,
                dry_run=args.llm_dry_run and not args.llm_live,
                max_calls_per_trial=args.max_llm_calls,
                max_tokens_per_trial=args.max_llm_tokens,
                cache_path=args.cache,
                topology_mode=mode,
            )
            for mode in modes
        ]
        if args.json:
            print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
        else:
            print("\n\n".join(format_ablation_table(rep) for rep in reports))
        return

    if args.ablation:
        for topo, n in (("naive_majority", 3), ("evidence_verifier", 3)):
            rep = run_coupled_ablation(seeds=seeds, topology=topo, num_agents=n)
            print(json.dumps(rep, indent=2) if args.json else format_ablation_table(rep))
        return

    if args.llm_dry_run or args.llm_live:
        results = []
        for s in seeds[: max(1, min(args.seeds, 5))]:
            guard = LLMBudgetGuard(max_calls=args.max_llm_calls, max_tokens=args.max_llm_tokens)
            policy = GeminiSwarmPolicy(
                model=args.llm_model,
                coordinator_model=args.coordinator_model,
                budget_guard=guard,
                dry_run=args.llm_dry_run and not args.llm_live,
                cache_path=args.cache,
            )
            results.append(run_llm_fault_aggregation(seed=s, policy=policy, num_agents=3))
        if args.json:
            print(json.dumps([asdict(r) for r in results], indent=2))
        else:
            mode = "LIVE" if args.llm_live else "DRY-RUN"
            route = (
                f"coord={args.coordinator_model}+workers={args.llm_model}"
                if args.coordinator_model
                else args.llm_model
            )
            print(f"Gemini Swarm Adapter ({mode}, model={route}, {len(results)} seeds)")
            for r in results:
                print(
                    f"  seed={r.seed} solved={r.solved} acc={r.accuracy:.2f} "
                    f"fault_det={r.fault_detected} calls={r.details['llm_calls']} tokens={r.details['llm_tokens']}"
                )
        return

    report = run_benchmark(seeds=seeds)
    print(report_to_json(report) if args.json else format_report_table(report))


if __name__ == "__main__":
    main()
