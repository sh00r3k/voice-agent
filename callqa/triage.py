"""Triage: decide who (if anyone) needs to look at this call.

Policy is data (config/triage.yaml), the function is pure, every decision carries reasons.
"""

from __future__ import annotations

from typing import Any

from callqa.schemas import (
    SEVERITY_ORDER,
    CriticReview,
    FactCheckResult,
    Flag,
    Scorecard,
    TriageDecision,
)


def decide(
    *,
    score_pct: float,
    critic: CriticReview,
    flags: list[Flag],
    error_codes: list[str],
    fact_check: FactCheckResult,
    policy: dict[str, Any],
    scorecard: Scorecard | None = None,
) -> TriageDecision:
    urgent_cfg, auto_cfg = policy["urgent"], policy["auto_pass"]
    version = str(policy.get("version", ""))
    reasons: list[str] = []

    for f in flags:
        if f.severity in urgent_cfg.get("flag_severities", []):
            reasons.append(f"{f.severity} flag {f.id}: {f.title}")
    hall_fields = set(urgent_cfg.get("hallucination_fields", []))
    for c in fact_check.mismatches:
        if c.claim.field in hall_fields:
            reasons.append(
                f"hallucinated {c.claim.field}: agent said {c.claim.value!r}, "
                f"CRM has {c.crm_value!r}"
            )
    for code in error_codes:
        if code in urgent_cfg.get("error_codes", []):
            reasons.append(f"urgent error code {code}")
    if score_pct < urgent_cfg.get("score_below_pct", -1):
        reasons.append(f"score {score_pct:.0f}% below {urgent_cfg['score_below_pct']}%")
    if reasons:
        return TriageDecision(queue="urgent", reasons=_dedup(reasons), policy_version=version)

    max_sev = SEVERITY_ORDER[auto_cfg.get("max_flag_severity", "low")]
    blocking = [f for f in flags if SEVERITY_ORDER[f.severity] > max_sev]
    if score_pct < auto_cfg["min_score_pct"]:
        reasons.append(f"score {score_pct:.0f}% below auto-pass bar {auto_cfg['min_score_pct']}%")
    if critic.verdict not in auto_cfg.get("critic_verdicts", ["agree"]):
        upgrade_only = scorecard is not None and not critic_downgraded(critic, scorecard)
        if not (upgrade_only and auto_cfg.get("ignore_upgrade_only_critic", False)):
            reasons.append(f"critic verdict is {critic.verdict} (lowered a score or added codes)")
    reasons += [f"{f.severity} flag {f.id}: {f.title}" for f in blocking]
    if reasons:
        return TriageDecision(queue="human_review", reasons=reasons, policy_version=version)

    return TriageDecision(
        queue="auto_pass",
        reasons=[
            f"score {score_pct:.0f}% >= {auto_cfg['min_score_pct']}%",
            "critic agrees with scorer"
            if critic.verdict == "agree"
            else "critic only raised scores (scorer was too strict)",
            "no flags above " + auto_cfg.get("max_flag_severity", "low"),
        ],
        policy_version=version,
    )


def critic_downgraded(critic: CriticReview, scorecard: Scorecard) -> bool:
    """True if the critic found the call WORSE than the scorer did."""
    orig = {s.stage: s for s in scorecard.stages}
    for c in critic.corrections:
        if c.add_error_codes or c.corrected_score < orig[c.stage].score:
            return True
    return False


def _dedup(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
