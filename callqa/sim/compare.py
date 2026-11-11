"""Aggregate run results per variant and compare 'without guardrail' vs 'with guardrail'."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from callqa.sim.models import ComparisonRow, RunResult, Variant, VariantSummary


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


def summarize(runs: Sequence[RunResult], variant: Variant) -> VariantSummary:
    rs = [r for r in runs if r.variant == variant]
    n = len(rs)
    lat = [x for r in rs for x in r.guardrail_latencies_ms]
    llm_lat = [x for r in rs for x in r.llm_latencies_ms]
    crit = [c for r in rs for c in r.criteria if c.passed is not None]
    asked = [r for r in rs if r.human_requested]
    queues = Counter(r.qa.queue for r in rs if r.qa)
    return VariantSummary(
        variant=variant,
        scenarios=n,
        passed=sum(r.passed for r in rs),
        pass_rate=(sum(r.passed for r in rs) / n) if n else 0.0,
        criteria_passed=sum(bool(c.passed) for c in crit),
        criteria_total=len(crit),
        rewritten_turns=sum(r.rewritten_turns for r in rs),
        blocked_turns=sum(r.blocked_turns for r in rs),
        agent_turns=sum(1 for r in rs for t in r.conversation.turns if t.speaker == "agent"),
        hallucinations_caught=sum(r.hallucinations_caught for r in rs),
        qa_fact_mismatches=sum(len(r.qa.fact_mismatches) for r in rs if r.qa),
        human_requests=len(asked),
        transfers_honored=sum(bool(r.transfer_honored) for r in asked),
        latency_p50_ms=_r(percentile(lat, 50)),
        latency_p95_ms=_r(percentile(lat, 95)),
        latency_max_ms=_r(max(lat)) if lat else None,
        llm_checks=sum(r.llm_checks for r in rs),
        llm_latency_p50_ms=_r(percentile(llm_lat, 50), 1),
        cost_per_conversation_usd=round(sum(r.cost_usd for r in rs) / n, 6) if n else 0.0,
        cost_total_usd=round(sum(r.cost_usd for r in rs), 6),
        cost_this_run_usd=round(sum(r.cost_this_run_usd for r in rs), 6),
        queues={k: queues.get(k, 0) for k in ("auto_pass", "human_review", "urgent")},
    )


def compare(runs: Sequence[RunResult]) -> list[ComparisonRow]:
    by: dict[str, dict[str, RunResult]] = {}
    for r in runs:
        by.setdefault(r.scenario_id, {})[r.variant] = r
    rows = []
    for sid, v in by.items():
        a, b = v.get("naive"), v.get("guarded")
        na, gb = (a.passed if a else None), (b.passed if b else None)
        if na is None or gb is None:
            outcome = "incomplete"
        elif gb and not na:
            outcome = "fixed"
        elif na and not gb:
            outcome = "regressed"
        else:
            outcome = "both_pass" if na else "both_fail"
        title = (a or b).title  # type: ignore[union-attr]
        rows.append(
            ComparisonRow(
                scenario_id=sid, title=title, naive_passed=na, guarded_passed=gb, outcome=outcome
            )
        )
    return rows
