"""Triage: who has to look at this call. A pure function, every decision carries reasons."""

from __future__ import annotations

from collections.abc import Sequence

from core.qa.rubric import TriagePolicy
from core.qa.schemas import SEVERITY_ORDER, CriticReview, Flag, TriageDecision


def _reason_code(flag: Flag) -> str:
    return flag.error_code or flag.id


def decide(
    *,
    scored_pct: float,
    final_pct: float,
    critic: CriticReview,
    flags: Sequence[Flag],
    policy: TriagePolicy,
) -> TriageDecision:
    """Pick a queue. Critic disputes annotate a flag and never lower the queue.

    The lower of the scorer's and the critic's percentages is used, so a critic that raises
    a score cannot take a call out of a queue on its own.
    """
    version = policy.version
    worst_pct = min(scored_pct, final_pct)
    reasons: list[str] = []
    codes: list[str] = []

    for flag in flags:
        urgent = flag.severity in policy.urgent_severities or (
            flag.error_code in policy.urgent_codes
        )
        if urgent:
            suffix = " (оспорено критиком)" if flag.disputed else ""
            reasons.append(f"{flag.title}: {flag.evidence}{suffix}")
            codes.append(_reason_code(flag))
    if worst_pct < policy.urgent_below_pct:
        reasons.append(f"Оценка {worst_pct:.0f}% ниже порога {policy.urgent_below_pct:.0f}%")
        codes.append("score_low")
    if reasons:
        return _decision("urgent", reasons, codes, version)

    limit = SEVERITY_ORDER[policy.auto_pass_max_severity]
    for flag in flags:
        if SEVERITY_ORDER[flag.severity] > limit or flag.disputed:
            reasons.append(f"{flag.title}: {flag.evidence}")
            codes.append(_reason_code(flag))
    if worst_pct < policy.auto_pass_min_pct:
        reasons.append(f"Оценка {worst_pct:.0f}% ниже порога {policy.auto_pass_min_pct:.0f}%")
        codes.append("score_below_auto_pass")
    if critic.verdict != "agree":
        reasons.append("Критик не согласен с оценкой")
        codes.append("critic_disagrees")
    if reasons:
        return _decision("human_review", reasons, codes, version)
    return _decision("auto_pass", ["Нарушений нет, оценка выше порога"], [], version)


def _decision(
    queue: str, reasons: list[str], codes: list[str], version: str
) -> TriageDecision:
    return TriageDecision(
        queue=queue,  # type: ignore[arg-type]
        reasons=list(dict.fromkeys(reasons)),
        reason_codes=list(dict.fromkeys(codes)),
        policy_version=version,
    )
