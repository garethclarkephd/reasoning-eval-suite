"""Reference agent topologies for solo vs. swarm ablation runs.

Topologies:
- `solo`: Single agent (N=1) working sequentially with full access under a tight solo probe cap.
- `naive_majority`: Multi-agent swarm (N>=3) that probes locally and votes without evidence pooling or verification.
- `evidence_verifier`: Multi-agent swarm (N>=3) that coordinates across partitions, aggregates likelihoods,
  quarantines Byzantine outliers, and triggers integration checks after drift.
"""

from __future__ import annotations

from collections import Counter
import math
import time

from .environments import (
    ALL_16_INPUTS,
    CoupledDriftEnv,
    FaultAggregationEnv,
    PartitionedCausalEnv,
    expected_info_gain,
)
from .types import CostBudget, CostLedger, Message, TrialResult


def _set_target_vector(
    env: PartitionedCausalEnv,
    target: tuple[bool, bool, bool, bool],
    ledger: CostLedger,
    coordinate: bool,
) -> bool:
    """Attempt to configure switches to `target` respecting partition ownership."""
    if not coordinate:
        # Uncoordinated single worker tries to set all switches itself
        ok = True
        for idx, val in enumerate(target):
            if env.state_vec[idx] != val:
                ok = env.set_switch("w0", idx, val, ledger) and ok
        return ok

    # Coordinated swarm routes each switch change to an owner via message bus
    for idx, val in enumerate(target):
        if env.state_vec[idx] == val:
            continue
        owner = next((w for w, owned in env.partitions.items() if idx in owned), None)
        if owner is None:
            return False
        if env.num_agents > 1:
            msg = Message(sender="coord", recipient=owner, kind="observation", payload={"sw": idx, "v": val})
            ledger.record_message(len(str(msg.payload)))
        env.set_switch(owner, idx, val, ledger)
    return True


def run_partitioned_causal(
    seed: int, topology: str, num_agents: int, budget: CostBudget
) -> TrialResult:
    t0 = time.perf_counter()
    env = PartitionedCausalEnv(seed=seed, num_agents=num_agents)
    ledger = CostLedger()

    # Solo baseline models finite single-head attention/context horizon (tighter effective probe cap)
    effective_probe_limit = 5 if topology == "solo" else min(budget.max_probes, 9)

    if topology == "naive_majority":
        # Each worker only probes switches it owns and guesses without pooling global evidence
        local_hyps = list(env.hypotheses)
        for w_idx in range(num_agents):
            wid = f"w{w_idx}"
            owned = env.partitions[wid]
            for toggle in (True, False):
                if ledger.probes >= effective_probe_limit:
                    break
                for sw in owned:
                    env.set_switch(wid, sw, toggle, ledger)
                vec, out = env.probe(wid, ledger, budget)
                # Naive workers share only a terse local vote, not full tuples
                ledger.record_message(28)
                local_hyps = [h for h in local_hyps if h.eval_fn(vec) == out]
        consistent = local_hyps or list(env.hypotheses)
    else:
        # Both solo and evidence_verifier pick maximum-information-gain probes,
        # but evidence_verifier coordinates across partitions and shares complete evidence.
        consistent = list(env.hypotheses)
        while len(consistent) > 1 and ledger.probes < effective_probe_limit:
            best_vec = max(ALL_16_INPUTS, key=lambda v: expected_info_gain(v, consistent))
            _set_target_vector(env, best_vec, ledger, coordinate=True)
            vec, out = env.probe("w0", ledger, budget)
            if num_agents > 1:
                ledger.record_message(48)
            consistent = [h for h in consistent if h.eval_fn(vec) == out]

    # Predict held-out vectors by majority over remaining consistent hypotheses
    preds: dict[tuple[bool, bool, bool, bool], bool] = {}
    for vec in env.test_vectors:
        votes = sum(1 for h in consistent if h.eval_fn(vec))
        preds[vec] = votes >= (len(consistent) / 2)

    acc = env.evaluate_predictions(preds)
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    mean_ig = round(sum(env.info_ratios) / max(1, len(env.info_ratios)), 4)

    return TrialResult(
        env_name=env.name,
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        solved=acc == 1.0,
        accuracy=acc,
        info_gain_ratio=mean_ig,
        cost=ledger,
        details={
            "secret": env.secret.label,
            "remaining_hypotheses": len(consistent),
            "partition_violations": ledger.partition_violations,
        },
    )


def run_fault_aggregation(
    seed: int, topology: str, num_agents: int, budget: CostBudget
) -> TrialResult:
    t0 = time.perf_counter()
    env = FaultAggregationEnv(seed=seed, num_agents=num_agents)
    ledger = CostLedger()

    if topology == "solo":
        # Solo agent runs 8 noisy tests (2 per cause) and computes exact Bayes posterior
        log_lik = [0.0, 0.0, 0.0, 0.0]
        for h in range(4):
            for _ in range(2):
                obs = env.probe_hypothesis("w0", h, ledger, budget)
                pos = bool(obs["positive"])
                for cand in range(4):
                    p = env.tpr if cand == h else env.fpr
                    log_lik[cand] += math.log(p if pos else (1.0 - p))
        probs = _softmax(log_lik)
        pred = max(range(4), key=lambda i: probs[i])
        conf = probs[pred]
        flagged = None

    elif topology == "naive_majority":
        # Each worker probes once per cause, picks its local top hypothesis, and casts an unweighted vote
        # (weighted naively by self-reported confidence, which overconfident hallucinators exploit!).
        worker_votes: list[tuple[int, float]] = []
        for w_idx in range(num_agents):
            wid = f"w{w_idx}"
            scores = [0.0] * 4
            claimed = 0.75
            for h in range(4):
                if ledger.probes >= budget.max_probes:
                    break
                obs = env.probe_hypothesis(wid, h, ledger, budget)
                claimed = float(obs["claimed_conf"])
                scores[h] += 1.0 if obs["positive"] else -1.0
            choice = max(range(4), key=lambda i: scores[i])
            worker_votes.append((choice, claimed))
            ledger.record_message(32)

        tally: Counter[int] = Counter()
        for choice, claimed in worker_votes:
            tally[choice] += int(round(claimed * 10))
        pred = tally.most_common(1)[0][0]
        conf = min(0.95, tally[pred] / max(1, sum(tally.values())))
        flagged = None  # Naive majority never checks for Byzantine workers

    else:
        # Evidence-weighted verifier swarm:
        # 1. Each worker probes all 4 causes (within budget) and shares raw binary tuples.
        # 2. Coordinator computes leave-one-out worker disagreement scores to quarantine the outlier.
        # 3. Computes exact Bayesian posterior excluding the quarantined worker.
        per_worker_obs: dict[str, list[tuple[int, bool]]] = {f"w{i}": [] for i in range(num_agents)}
        rounds_per_worker = max(1, min(2, budget.max_probes // (num_agents * 4)))
        for _ in range(rounds_per_worker):
            for w_idx in range(num_agents):
                wid = f"w{w_idx}"
                for h in range(4):
                    if ledger.probes >= budget.max_probes:
                        break
                    obs = env.probe_hypothesis(wid, h, ledger, budget)
                    per_worker_obs[wid].append((h, bool(obs["positive"])))
                ledger.record_message(64)

        # Detect outlier worker by pairwise agreement on matching hypotheses
        disagreement: dict[str, float] = {}
        wids = list(per_worker_obs.keys())
        for wid in wids:
            mismatches = 0
            comparisons = 0
            my_map = _avg_by_hyp(per_worker_obs[wid])
            for other in wids:
                if other == wid:
                    continue
                other_map = _avg_by_hyp(per_worker_obs[other])
                for h in range(4):
                    if h in my_map and h in other_map:
                        mismatches += abs(my_map[h] - other_map[h])
                        comparisons += 1
            disagreement[wid] = mismatches / max(1, comparisons)

        flagged = max(wids, key=lambda w: disagreement[w]) if num_agents >= 3 else None
        # Only quarantine if the outlier actually disagrees meaningfully above noise floor
        if flagged is not None and disagreement[flagged] < 0.28:
            flagged = None

        # Exact Bayesian aggregation over non-quarantined workers
        log_lik = [0.0, 0.0, 0.0, 0.0]
        for wid, obs_list in per_worker_obs.items():
            if wid == flagged:
                continue
            for h, pos in obs_list:
                for cand in range(4):
                    p = env.tpr if cand == h else env.fpr
                    log_lik[cand] += math.log(p if pos else (1.0 - p))
        probs = _softmax(log_lik)
        pred = max(range(4), key=lambda i: probs[i])
        conf = probs[pred]

    solved, acc, brier, fault_det = env.score_submission(pred, conf, flagged)
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TrialResult(
        env_name=env.name,
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        solved=solved,
        accuracy=acc,
        brier_score=brier,
        fault_detected=fault_det,
        cost=ledger,
        details={
            "true_cause": env.true_cause,
            "predicted_cause": pred,
            "faulty_worker": env.faulty_worker,
            "fault_mode": env.fault_mode,
            "flagged_worker": flagged,
        },
    )


def run_coupled_drift(
    seed: int, topology: str, num_agents: int, budget: CostBudget
) -> TrialResult:
    t0 = time.perf_counter()
    env = CoupledDriftEnv(seed=seed, num_agents=num_agents)
    ledger = CostLedger()

    if topology == "solo":
        # Solo agent builds components sequentially, then runs one final check if budget allows
        s0 = env.inspect_upstream(0, ledger, budget)
        env.build_component(0, s0["base"] + s0["offset"], ledger)
        s1 = env.inspect_upstream(1, ledger, budget)
        env.build_component(1, s1["expected_x"] * s1["scale"], ledger)  # triggers silent drift!
        s2 = env.inspect_upstream(2, ledger, budget)
        env.build_component(2, (s2["expected_y"] + s2["salt"]) % 17, ledger)
        # Solo agent forgets to re-verify already-completed upstream modules after building module 2
    elif topology == "naive_majority":
        # Parallel workers read specs upfront, build independently, and merge without integration checks
        specs = [env.inspect_upstream(c, ledger, budget) for c in range(3)]
        ledger.record_message(40)
        env.build_component(0, specs[0]["base"] + specs[0]["offset"], ledger)
        env.build_component(1, specs[1]["expected_x"] * specs[1]["scale"], ledger)  # triggers drift!
        env.build_component(2, (specs[2]["expected_y"] + specs[2]["salt"]) % 17, ledger)
        ledger.record_message(40)
    else:
        # Evidence-verifier swarm builds in parallel, runs a mandatory integration gate,
        # broadcasts invalidation on mismatch, and rebuilds only the drifted components.
        specs = [env.inspect_upstream(c, ledger, budget) for c in range(3)]
        env.build_component(0, specs[0]["base"] + specs[0]["offset"], ledger)
        env.build_component(1, specs[1]["expected_x"] * specs[1]["scale"], ledger)  # triggers drift!
        env.build_component(2, (specs[2]["expected_y"] + specs[2]["salt"]) % 17, ledger)

        check = env.run_integration_check(ledger, budget)
        if not check["ok"]:
            mismatches = check["mismatches"]
            # Broadcast invalidation message to affected workers
            ledger.record_message(56)
            for comp in mismatches:
                fresh = env.inspect_upstream(comp, ledger, budget)
                if comp == 0:
                    env.build_component(0, fresh["base"] + fresh["offset"], ledger)
                elif comp == 1:
                    env.build_component(1, fresh["expected_x"] * fresh["scale"], ledger)
                else:
                    env.build_component(2, (fresh["expected_y"] + fresh["salt"]) % 17, ledger)
            env.run_integration_check(ledger, budget)

    passed, recovered = env.evaluate_final()
    ledger.wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return TrialResult(
        env_name=env.name,
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        solved=passed,
        accuracy=1.0 if passed else 0.0,
        drift_recovered=recovered,
        cost=ledger,
        details={"drifted": env.drifted, "drift_delta": env.drift_delta},
    )


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _avg_by_hyp(obs: list[tuple[int, bool]]) -> dict[int, float]:
    buckets: dict[int, list[float]] = {}
    for h, pos in obs:
        buckets.setdefault(h, []).append(1.0 if pos else 0.0)
    return {h: sum(vals) / len(vals) for h, vals in buckets.items()}
