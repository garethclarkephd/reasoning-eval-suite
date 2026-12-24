"""Verification suite for the Reasoning & Swarm Evaluation Harness."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from reasoning_eval.debrief import analyze_telemetry, format_debrief
from reasoning_eval.environments import (
    ALL_16_INPUTS,
    CoupledDriftEnv,
    FaultAggregationEnv,
    PartitionedCausalEnv,
    build_causal_hypotheses,
)
from reasoning_eval.llm_adapter import (
    ACTION_JSON_SCHEMA,
    COUPLED_ACTION_SCHEMA,
    GeminiSwarmPolicy,
    LLMBudgetGuard,
    build_json_response_format,
    run_llm_coupled_ablation,
    run_llm_coupled_microworld,
    run_llm_fault_aggregation,
)
from reasoning_eval.microworld import (
    ABLATION_CONFIGS,
    CoupledMicroWorldEnv,
    StressConfig,
    format_ablation_table,
    run_coupled_ablation,
    run_coupled_microworld,
)
from reasoning_eval.runner import format_report_table, report_to_json, run_benchmark
from reasoning_eval.types import CostBudget, CostLedger, mean_ci95


def test_causal_hypothesis_space_has_30_unique_truth_tables() -> None:
    hyps = build_causal_hypotheses()
    assert len(hyps) == 30
    tables = {tuple(h.eval_fn(v) for v in ALL_16_INPUTS) for h in hyps}
    assert len(tables) == 30


def test_partition_boundaries_are_enforced() -> None:
    for n in (2, 3, 4, 5):
        env = PartitionedCausalEnv(seed=42, num_agents=n)
        union = set().union(*env.partitions.values())
        assert union == {0, 1, 2, 3}
        for owned in env.partitions.values():
            assert 0 < len(owned) < 4

    env = PartitionedCausalEnv(seed=42, num_agents=3)
    ledger = CostLedger()
    owned = set(env.partitions["w0"])
    unowned = next(i for i in range(4) if i not in owned)
    assert env.set_switch("w0", unowned, True, ledger) is False
    assert ledger.partition_violations == 1
    owned_sw = next(iter(owned))
    assert env.set_switch("w0", owned_sw, True, ledger) is True


def test_fault_aggregation_injects_byzantine_worker_only_for_swarms() -> None:
    solo_env = FaultAggregationEnv(seed=7, num_agents=1)
    assert solo_env.faulty_worker is None
    swarm_env = FaultAggregationEnv(seed=7, num_agents=3)
    assert swarm_env.faulty_worker in {"w0", "w1", "w2"}
    assert swarm_env.fault_mode in {"inverted_sensor", "overconfident_wrong"}


def test_coupled_drift_shifts_upstream_after_two_builds() -> None:
    env = CoupledDriftEnv(seed=99, num_agents=3)
    ledger = CostLedger()
    budget = CostBudget()
    initial_offset = env.offset
    s0 = env.inspect_upstream(0, ledger, budget)
    env.build_component(0, s0["base"] + s0["offset"], ledger)
    assert env.drifted is False
    s1 = env.inspect_upstream(1, ledger, budget)
    env.build_component(1, s1["expected_x"] * s1["scale"], ledger)
    assert env.drifted is True
    assert env.offset == initial_offset + env.drift_delta


def test_coupled_microworld_toggles_and_leave_one_out_ablation() -> None:
    no_noise = CoupledMicroWorldEnv(seed=11, num_agents=3, stress=StressConfig("no_noise", False, True, True, True))
    assert no_noise.sensor_accuracy("quick") == 1.0
    no_conf = CoupledMicroWorldEnv(seed=11, num_agents=3, stress=StressConfig("no_conf", True, False, True, True))
    assert no_conf.causal_graph == "x_to_y"
    no_byz = CoupledMicroWorldEnv(seed=11, num_agents=3, stress=StressConfig("no_byz", True, True, True, False))
    assert no_byz.faulty_worker is None

    seeds = list(range(301, 321))
    naive_ab = run_coupled_ablation(seeds=seeds, topology="naive_majority", num_agents=3)
    verif_ab = run_coupled_ablation(seeds=seeds, topology="evidence_verifier", num_agents=3)
    assert verif_ab["conditions"]["full_coupled"]["mean_accuracy"] > naive_ab["conditions"]["full_coupled"]["mean_accuracy"]
    # Removing drift or confounder should measurably raise naive_majority accuracy
    assert naive_ab["stressor_attribution_delta"]["drift"] > 0.1
    assert naive_ab["stressor_attribution_delta"]["confounder"] > 0.1
    assert "Leave-One-Out Ablation" in format_ablation_table(verif_ab)


def test_llm_adapter_dry_run_cache_and_budget_guard(tmp_path: Path) -> None:
    # 1. Zero-cost dry-run exercises full trial loop
    dry_policy = GeminiSwarmPolicy(dry_run=True, budget_guard=LLMBudgetGuard(max_calls=20, max_tokens=1000))
    res = run_llm_fault_aggregation(seed=501, policy=dry_policy, num_agents=3)
    assert res.topology == "llm:dry_run"
    assert res.details["llm_tokens"] == 0
    assert res.details["llm_calls"] > 0

    # 2. Mock google-genai Interactions client verifies exact schema, token accounting, and disk caching
    calls: list[dict[str, object]] = []

    class FakeInteractions:
        def create(self, **kwargs: object) -> object:
            calls.append(kwargs)
            assert kwargs["response_format"] == build_json_response_format(ACTION_JSON_SCHEMA)
            assert kwargs["store"] is False
            payload = {"action": "commit", "predicted_cause": 1, "confidence": 0.82, "flagged_worker": "w1"}
            return SimpleNamespace(output_text=json.dumps(payload), usage=SimpleNamespace(total_tokens=210))

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    cache_file = tmp_path / "llm_cache.json"

    p1 = GeminiSwarmPolicy(model="example-worker-model", cache_path=cache_file, client=fake_client)
    r1 = run_llm_fault_aggregation(seed=502, policy=p1, num_agents=3)
    assert len(calls) == 1
    assert r1.details["llm_tokens"] == 210
    assert cache_file.exists()

    # Re-running same seed hits disk cache and makes zero new API calls
    p2 = GeminiSwarmPolicy(model="example-worker-model", cache_path=cache_file, client=fake_client)
    r2 = run_llm_fault_aggregation(seed=502, policy=p2, num_agents=3)
    assert len(calls) == 1
    assert r2.details["llm_tokens"] == 210
    assert r2.details["billed_llm_tokens"] == 0

    # 3. Hard budget ceiling halts cleanly without raising unhandled error
    tight = GeminiSwarmPolicy(
        model="example-worker-model",
        budget_guard=LLMBudgetGuard(max_calls=0, max_tokens=0),
        client=fake_client,
    )
    r_halt = run_llm_fault_aggregation(seed=503, policy=tight, num_agents=3)
    assert r_halt.details["budget_halted"] is True
    assert len(calls) == 1


def test_llm_coupled_microworld_and_ablation(tmp_path: Path) -> None:
    # 1. Zero-cost dry-run coupled ablation across 5 seeds
    ab = run_llm_coupled_ablation(seeds=list(range(401, 406)), dry_run=True)
    assert ab["topology"] == "llm:dry_run"
    assert ab["total_llm_tokens"] == 0
    assert ab["conditions"]["full_coupled"]["mean_accuracy"] >= 0.70

    # 2. Mock google-genai client verifies COUPLED_ACTION_SCHEMA + caching + token accounting
    coupled_calls: list[dict[str, object]] = []

    class FakeCoupledInteractions:
        def create(self, **kwargs: object) -> object:
            coupled_calls.append(kwargs)
            assert kwargs["response_format"] == build_json_response_format(COUPLED_ACTION_SCHEMA)
            assert kwargs["store"] is False
            out = {"action": "commit", "predicted_fault": 0, "predicted_graph": "x_to_y", "flagged_worker": None}
            return SimpleNamespace(output_text=json.dumps(out), usage=SimpleNamespace(total_tokens=185))

    fake_client = SimpleNamespace(interactions=FakeCoupledInteractions())
    cache_file = tmp_path / "coupled_cache.json"

    p1 = GeminiSwarmPolicy(model="example-worker-model", cache_path=cache_file, client=fake_client)
    r1 = run_llm_coupled_microworld(seed=601, policy=p1, num_agents=3)
    assert len(coupled_calls) == 1
    assert r1.details["llm_tokens"] == 185

    p2 = GeminiSwarmPolicy(model="example-worker-model", cache_path=cache_file, client=fake_client)
    r2 = run_llm_coupled_microworld(seed=601, policy=p2, num_agents=3)
    assert len(coupled_calls) == 1
    assert r2.details["llm_tokens"] == 185
    assert r2.details["billed_llm_tokens"] == 0


def test_heterogeneous_coordinator_worker_routing(tmp_path: Path) -> None:
    # 1. Dry-run heterogeneous coupled ablation splits worker and coordinator calls
    ab = run_llm_coupled_ablation(
        seeds=list(range(401, 404)),
        model="example-worker-model",
        coordinator_model="example-coordinator-model",
        dry_run=True,
    )
    assert ab["topology"] == "llm:dry_run:coord=example-coordinator-model+workers=example-worker-model"
    assert ab["calls_by_model"]["example-worker-model"] > 0
    assert ab["calls_by_model"]["example-coordinator-model"] == 15
    assert ab["conditions"]["full_coupled"]["mean_accuracy"] >= 0.70

    # 2. Mock client verifies worker proposals route to worker model and final commit routes to coordinator model
    routed_calls: list[tuple[str, str]] = []

    class FakeHeteroInteractions:
        def create(self, **kwargs: object) -> object:
            model = str(kwargs["model"])
            payload = json.loads(str(kwargs["input"]))
            role = str(payload["role"])
            routed_calls.append((role, model))
            assert kwargs["response_format"] == build_json_response_format(COUPLED_ACTION_SCHEMA)
            if role == "worker":
                # Worker proposes commit -> harness queues vote instead of ending trial early
                out = {"action": "commit", "predicted_fault": 1, "predicted_graph": "x_to_y", "flagged_worker": None}
                return SimpleNamespace(output_text=json.dumps(out), usage=SimpleNamespace(total_tokens=110))
            out = {"action": "commit", "predicted_fault": 0, "predicted_graph": "z_confounds", "flagged_worker": "w2"}
            return SimpleNamespace(output_text=json.dumps(out), usage=SimpleNamespace(total_tokens=260))

    fake_client = SimpleNamespace(interactions=FakeHeteroInteractions())
    policy = GeminiSwarmPolicy(
        model="example-worker-model",
        coordinator_model="example-coordinator-model",
        cache_path=tmp_path / "hetero_cache.json",
        client=fake_client,
    )
    res = run_llm_coupled_microworld(seed=610, policy=policy, num_agents=3)
    assert routed_calls[:3] == [
        ("worker", "example-worker-model"),
        ("worker", "example-worker-model"),
        ("worker", "example-worker-model"),
    ]
    assert routed_calls[3] == ("coordinator", "example-coordinator-model")
    assert res.topology == "llm:coord=example-coordinator-model+workers=example-worker-model"
    assert res.details["predicted_graph"] == "z_confounds"
    assert res.details["flagged_worker"] == "w2"
    assert res.details["calls_by_model"] == {"example-worker-model": 3, "example-coordinator-model": 1}
    assert res.details["tokens_by_model"] == {"example-worker-model": 330, "example-coordinator-model": 260}


def test_fixed_model_topology_ablation_modes(tmp_path: Path) -> None:
    seeds = list(range(411, 416))
    solo_ab = run_llm_coupled_ablation(seeds=seeds, dry_run=True, topology_mode="solo")
    naive_ab = run_llm_coupled_ablation(seeds=seeds, dry_run=True, topology_mode="naive_majority")
    verif_ab = run_llm_coupled_ablation(seeds=seeds, dry_run=True, topology_mode="evidence_verifier")

    assert solo_ab["num_agents"] == 1
    assert solo_ab["topology"] == "llm:dry_run:solo"
    assert naive_ab["topology"] == "llm:dry_run:naive_majority"
    assert naive_ab["conditions"]["full_coupled"]["fault_detection_rate"] == 0.0
    assert verif_ab["conditions"]["full_coupled"]["mean_accuracy"] > naive_ab["conditions"]["full_coupled"]["mean_accuracy"]

    # Mock client verifies naive_majority enforces strict worker isolation and unweighted majority vote
    seen_workers: list[str] = []

    class FakeIsolatedInteractions:
        def create(self, **kwargs: object) -> object:
            payload = json.loads(str(kwargs["input"]))
            wid = str(payload["worker_id"])
            seen_workers.append(wid)
            assert payload["inbox"] == []
            assert payload["observation"]["protocol"] == "naive_majority"
            for p in payload["observation"]["probes"]:
                assert p["worker"] == wid
            if not payload["observation"]["probes"]:
                out = {"action": "probe_fault", "probe_kind": "quick"}
            else:
                vote_graph = "y_to_x" if wid in {"w0", "w2"} else "z_confounds"
                vote_fault = 1 if wid in {"w0", "w2"} else 0
                out = {"action": "commit", "predicted_fault": vote_fault, "predicted_graph": vote_graph, "flagged_worker": "w1"}
            return SimpleNamespace(output_text=json.dumps(out), usage=SimpleNamespace(total_tokens=90))

    policy = GeminiSwarmPolicy(
        model="example-worker-model",
        cache_path=tmp_path / "naive_iso_cache.json",
        client=SimpleNamespace(interactions=FakeIsolatedInteractions()),
    )
    res = run_llm_coupled_microworld(seed=620, policy=policy, num_agents=3, topology_mode="naive_majority")
    assert set(seen_workers) == {"w0", "w1", "w2"}
    assert res.topology == "llm:example-worker-model:naive_majority"
    assert res.details["predicted_fault"] == 1
    assert res.details["predicted_graph"] == "y_to_x"
    assert res.details["flagged_worker"] is None
    assert res.fault_detected is False


def test_microworld_interventions_only_move_causal_descendants() -> None:
    descendants = {
        "x_to_y": {"x": "xy", "y": "y", "z": "z"},
        "y_to_x": {"x": "x", "y": "xy", "z": "z"},
        "z_confounds": {"x": "x", "y": "y", "z": "xyz"},
    }
    for graph, by_node in descendants.items():
        env = CoupledMicroWorldEnv(seed=1)
        env.causal_graph = graph
        for node, moved in by_node.items():
            for value in (0, 1):
                out = env.intervene_causal("w0", node, value, CostLedger(), CostBudget())
                assert out == {n: value if n in moved else 1 - value for n in "xyz"}, (graph, node, value)


def test_reference_verifier_identifies_every_causal_graph() -> None:
    seen = set()
    for seed in range(101, 126):
        d = run_coupled_microworld(seed, "evidence_verifier", 3, CostBudget()).details
        seen.add(d["true_graph"])
        assert d["predicted_graph"] == d["true_graph"], seed
    assert seen == {"x_to_y", "y_to_x", "z_confounds"}


def test_ablation_conditions_share_all_other_seeded_draws() -> None:
    def fingerprint(env: CoupledMicroWorldEnv) -> tuple[object, ...]:
        return env.initial_fault, env.rng.getstate()

    for seed in range(101, 126):
        full = CoupledMicroWorldEnv(seed, 3)
        for cfg in ABLATION_CONFIGS:
            env = CoupledMicroWorldEnv(seed, 3, cfg)
            assert fingerprint(env) == fingerprint(full), (seed, cfg.name)
            if cfg.enable_byzantine:
                assert env.faulty_worker == full.faulty_worker
            if cfg.enable_confounder:
                assert env.causal_graph == full.causal_graph


def _scripted_client(requests: list[dict[str, object]], tokens: int = 700) -> SimpleNamespace:
    """Fake Interactions client that answers each prompt with the dry-run policy."""
    scripted = GeminiSwarmPolicy(dry_run=True)

    def create(**kwargs: object) -> object:
        requests.append(kwargs)
        p = json.loads(str(kwargs["input"]))
        action = scripted._dry_run_coupled_decide(
            {**p["observation"], "worker_id": p["worker_id"], **p["remaining_budget"]}
        )
        return SimpleNamespace(output_text=json.dumps(action), usage=SimpleNamespace(total_tokens=tokens))

    return SimpleNamespace(interactions=SimpleNamespace(create=create))


def test_llm_prompts_do_not_reveal_ablation_condition() -> None:
    for mode in ("solo", "naive_majority", "evidence_verifier"):
        requests: list[dict[str, object]] = []
        run_llm_coupled_ablation([101, 102], dry_run=False, client=_scripted_client(requests), topology_mode=mode)
        text = json.dumps(requests)
        assert requests
        for leak in [cfg.name for cfg in ABLATION_CONFIGS] + ["nominal_acc"]:
            assert leak not in text, (mode, leak)


def test_replay_cache_reproduces_a_run_without_billing(tmp_path: Path) -> None:
    cache = tmp_path / "replay.json"
    for mode, coordinator in (("solo", None), ("naive_majority", None), ("evidence_verifier", "example-coordinator-model")):
        reports, billed = [], []
        for _ in range(2):
            requests: list[dict[str, object]] = []
            reports.append(
                run_llm_coupled_ablation(
                    [101, 102, 103],
                    dry_run=False,
                    client=_scripted_client(requests),
                    cache_path=cache,
                    topology_mode=mode,
                    coordinator_model=coordinator,
                )
            )
            billed.append(len(requests))
        first, replay = reports
        # Every trial samples its own responses: nothing is shared across seeds or conditions.
        assert billed == [first["total_llm_calls"], 0], mode
        assert first["billed_llm_calls"] == first["total_llm_calls"]
        assert replay["billed_llm_calls"] == replay["billed_llm_tokens"] == 0
        for key in ("conditions", "stressor_attribution_delta", "total_llm_calls", "total_llm_tokens"):
            assert replay[key] == first[key], (mode, key)


def test_mean_ci95_and_paired_ablation_intervals() -> None:
    assert mean_ci95([0.5]) is None
    assert mean_ci95([1.0, 1.0, 1.0]) == 0.0
    assert mean_ci95([0.0, 1.0] * 50) == 0.0985  # 1.96 * sample sd / sqrt(100)
    ab = run_coupled_ablation(seeds=range(101, 126))
    assert set(ab["stressor_attribution_ci95"]) == set(ab["stressor_attribution_delta"])
    assert ab["conditions"]["full_coupled"]["accuracy_ci95"] > 0


def test_debrief_analyzer_extracts_flags_and_diagnostics() -> None:
    sample = {
        "seed": 12345,
        "track": "new4",
        "telemetry": {
            "m6": {"score": 100, "rounds": [{"cfOk": True, "interventionsUsed": 2}, {"cfOk": True, "interventionsUsed": 2}]},
            "m7": {"score": 78, "rounds": [{"bayesErr": 0.06, "creditsSpent": 5}, {"bayesErr": 0.08, "creditsSpent": 6}]},
            "m8": {"score": 20, "rounds": [{"correct": False}]},
            "m9": {"score": 90, "trueCore": 2, "predictedCore": 2, "faultyWorker": "Nova", "faultMode": "inverted_sensor", "flaggedWorker": "Nova", "dispatches": [1, 2, 3, 4, 5]},
        },
    }
    summary = analyze_telemetry(sample)
    assert summary["axes_completed"] == 4
    assert any("Ceiling signal" in f for f in summary["calibration_flags"])
    assert any("Floor signal" in f for f in summary["calibration_flags"])
    text = format_debrief(summary)
    assert "Swarm Coordinator" in text
    assert "Bayesian Diagnosis" in text


def test_seeded_determinism_and_verifier_outperforms_naive_majority() -> None:
    seeds = list(range(201, 226))
    r1 = run_benchmark(seeds=seeds)
    r2 = run_benchmark(seeds=seeds)
    assert report_to_json(r1) == report_to_json(r2)

    by_key = {(s.env_name, s.topology, s.num_agents): s for s in r1.summaries}

    assert by_key[("partitioned_causal", "evidence_verifier", 3)].mean_accuracy > by_key[
        ("partitioned_causal", "naive_majority", 3)
    ].mean_accuracy
    assert by_key[("fault_aggregation", "naive_majority", 3)].fault_detection_rate == 0.0
    assert (by_key[("fault_aggregation", "evidence_verifier", 5)].fault_detection_rate or 0.0) >= 0.7
    assert by_key[("coupled_drift", "evidence_verifier", 3)].drift_recovery_rate == 1.0
    assert by_key[("coupled_drift", "naive_majority", 3)].drift_recovery_rate == 0.0
    assert by_key[("coupled_microworld", "evidence_verifier", 3)].mean_accuracy > by_key[
        ("coupled_microworld", "naive_majority", 3)
    ].mean_accuracy

    table = format_report_table(r1)
    assert "coupled_microworld" in table
