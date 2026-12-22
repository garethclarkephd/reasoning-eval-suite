"""Calibration and strategy debrief analyzer for browser sandbox Telemetry JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


AXIS_LABELS = {
    "m1a": "1. Fluid Abstraction",
    "m1b": "2. Adaptive Flexibility",
    "m2": "3. Active Discovery",
    "m3": "4. Strategic Planning",
    "m4": "5. Epistemic Calibration",
    "m6": "6. Causal Inference",
    "m7": "7. Bayesian Diagnosis",
    "m8": "8. Compositional Transfer",
    "m9": "9. Swarm Coordination",
}


def analyze_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract behavioral diagnostics and difficulty-calibration flags from sandbox JSON."""
    telemetry = payload.get("telemetry", payload)
    scores: dict[str, int] = {}
    findings: list[str] = []
    calibration_flags: list[str] = []

    for key, label in AXIS_LABELS.items():
        mod = telemetry.get(key)
        if not isinstance(mod, dict):
            continue
        score = mod.get("score")
        if isinstance(score, (int, float)):
            scores[label] = int(score)
            if score >= 95:
                calibration_flags.append(f"Ceiling signal on {label} ({score}/100): consider raising procedural difficulty.")
            elif score <= 25:
                calibration_flags.append(f"Floor signal on {label} ({score}/100): inspect UI friction or tier step size.")

    # Module-specific strategy insights
    m1a = telemetry.get("m1a", {})
    if m1a.get("rounds"):
        extra = sum(1 for r in m1a["rounds"] if r.get("examplesUsed", 2) > 2)
        solved = sum(1 for r in m1a["rounds"] if r.get("correct"))
        findings.append(f"Rule Induction: solved {solved}/{len(m1a['rounds'])} adaptive grids; requested 3rd example {extra} time(s).")

    m1b = telemetry.get("m1b", {})
    if m1b.get("totalTrials"):
        pe = m1b.get("perseverativeErrors", 0)
        npe = m1b.get("nonPerseverativeErrors", 0)
        findings.append(f"Rule Shift: {m1b['totalTrials']} trials with {pe} perseverative vs. {npe} exploratory error(s).")

    m2 = telemetry.get("m2", {})
    ratios = m2.get("infoGainRatios") or []
    if ratios:
        avg_ig = round((sum(ratios) / len(ratios)) * 100)
        findings.append(
            f"Black-Box Discovery: {avg_ig}% of optimal Bayesian info gain across {len(ratios)} tests "
            f"({m2.get('redundantCount', 0)} redundant; {m2.get('remainingAtTest', '?')} hypotheses left at commit)."
        )

    m4 = telemetry.get("m4", {})
    if m4.get("items"):
        bias_pct = round(float(m4.get("bias", 0.0)) * 100)
        stance = "well-calibrated" if abs(bias_pct) <= 8 else ("overconfident" if bias_pct > 8 else "underconfident")
        findings.append(
            f"Calibration Gauntlet: Brier {float(m4.get('brier', 0.0)):.3f} ({stance}, {bias_pct:+d}% bias); "
            f"spotted {round(float(m4.get('trapAccuracy', 0.0)) * 100)}% of underdetermined traps."
        )

    m6 = telemetry.get("m6", {})
    if m6.get("rounds"):
        avg_iv = sum(r.get("interventionsUsed", 0) for r in m6["rounds"]) / len(m6["rounds"])
        cf_ok = sum(1 for r in m6["rounds"] if r.get("cfOk"))
        findings.append(f"Causal Lab: {cf_ok}/{len(m6['rounds'])} counterfactuals right using {avg_iv:.1f} interventions on average.")

    m7 = telemetry.get("m7", {})
    if m7.get("rounds"):
        mean_err = sum(float(r.get("bayesErr", 0.0)) for r in m7["rounds"]) / len(m7["rounds"])
        mean_cr = sum(int(r.get("creditsSpent", 0)) for r in m7["rounds"]) / len(m7["rounds"])
        findings.append(f"Bayesian Diagnosis: mean posterior deviation {round(mean_err * 100)} percentage points from exact Bayes at {mean_cr:.1f} credits/round.")

    m9 = telemetry.get("m9", {})
    if m9.get("score") is not None:
        core_ok = m9.get("predictedCore") == m9.get("trueCore")
        fault_ok = m9.get("flaggedWorker") == m9.get("faultyWorker")
        findings.append(
            f"Swarm Coordinator: root cause {'identified' if core_ok else 'missed'}, "
            f"Byzantine worker ({m9.get('faultyWorker')}, {m9.get('faultMode')}) "
            f"{'quarantined' if fault_ok else 'missed'} in {len(m9.get('dispatches', []))} dispatches."
        )

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "seed": payload.get("seed"),
        "track": payload.get("track", "unknown"),
        "axes_completed": len(scores),
        "scores": scores,
        "strongest": ranked[0] if ranked else None,
        "stretch": ranked[-1] if ranked else None,
        "findings": findings,
        "calibration_flags": calibration_flags,
    }


def format_debrief(summary: dict[str, Any]) -> str:
    lines = [
        f"Pilot Telemetry Debrief (seed={summary['seed']}, track={summary['track']}, {summary['axes_completed']} axes)",
        "-" * 78,
    ]
    for label, score in summary["scores"].items():
        bar = "#" * (score // 5) + "." * (20 - score // 5)
        lines.append(f"  {label:<28} [{bar}] {score:>3}/100")
    if summary["findings"]:
        lines.append("-" * 78)
        lines.append("Behavioral Diagnostics:")
        for item in summary["findings"]:
            lines.append(f"  - {item}")
    if summary["calibration_flags"]:
        lines.append("-" * 78)
        lines.append("Difficulty Calibration Flags:")
        for flag in summary["calibration_flags"]:
            lines.append(f"  * {flag}")
    return "\n".join(lines)


def debrief_file(path: str | Path) -> str:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return format_debrief(analyze_telemetry(payload))
