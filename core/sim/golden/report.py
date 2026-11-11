"""Aggregating a run: accuracy by turn number, check type and scenario; cache and cost."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

from core.sim.golden.runner import Conversation, TurnResult

BUCKET = 10


def _rate(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _ratio(part: float, whole: float) -> float | None:
    return round(part / whole, 3) if whole else None


def _bucket(turn: int) -> str:
    start = (turn - 1) // BUCKET * BUCKET + 1
    return f"{start}-{start + BUCKET - 1}"


def _bucket_start(bucket: str) -> int:
    return int(bucket.split("-")[0])


def _grouped(turns: Sequence[TurnResult], key: Any) -> dict[str, float | None]:
    groups: dict[str, list[bool]] = {}
    for t in turns:
        groups.setdefault(key(t), []).append(bool(t.passed))
    return {k: _rate(v) for k, v in groups.items()}


def _accuracy(mine: Sequence[Conversation]) -> dict[str, Any]:
    checked = [t for c in mine for t in c.turns if t.passed is not None]
    by_turn = _grouped(checked, lambda t: _bucket(t.turn))
    return {
        "checks": len(checked),
        "pass_rate": _rate([bool(t.passed) for t in checked]),
        "by_turn": dict(sorted(by_turn.items(), key=lambda kv: _bucket_start(kv[0]))),
        "by_tag": dict(sorted(_grouped(checked, lambda t: t.tag or "-").items())),
        "by_scenario": {
            c.scenario: _rate([bool(t.passed) for t in c.turns if t.passed is not None])
            for c in mine
        },
        "errors": [f"{c.scenario}: {c.error}" for c in mine if c.error],
    }


def _cost(mine: Sequence[Conversation]) -> dict[str, Any]:
    usage = [t.usage for c in mine for t in c.turns if t.usage]
    fresh = sum(u.get("input_tokens", 0) for u in usage)
    read = sum(u.get("cache_read_input_tokens", 0) for u in usage)
    written = sum(u.get("cache_creation_input_tokens", 0) for u in usage)
    prompt_total = fresh + read + written
    later = [t.usage for c in mine for t in c.turns[1:]]  # the first request has no predecessor
    last = [c.turns[-1].usage.get("request_chars", 0) for c in mine if c.turns]
    latency = sorted(u["duration_api_ms"] for u in usage if "duration_api_ms" in u)
    return {
        "calls": len(usage),
        "reusable_prefix_share": _ratio(
            sum(u.get("prefix_reused_chars", 0) for u in later),
            sum(u.get("request_chars", 0) for u in later),
        ),
        "request_chars_last_turns": round(statistics.mean(last)) if last else None,
        "prompt_tokens": int(prompt_total),
        "cache_read_share": _ratio(read, prompt_total),
        "uncached_tokens_per_call": round((fresh + written) / len(usage)) if usage else None,
        "latency_ms_p50": statistics.median(latency) if latency else None,
        "latency_ms_p95": latency[min(len(latency) - 1, int(len(latency) * 0.95))]
        if latency
        else None,
        "cost_usd_list_price": round(sum(u.get("total_cost_usd", 0) for u in usage), 2),
    }


def summarize(conversations: Sequence[Conversation]) -> dict[str, Any]:
    """Per strategy, in the order strategies first appear."""
    out: dict[str, Any] = {}
    for name in dict.fromkeys(c.strategy for c in conversations):
        mine = [c for c in conversations if c.strategy == name]
        out[name] = {**_accuracy(mine), **_cost(mine)}
    return out


# --- markdown ----------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def _section(title: str, table: list[str]) -> list[str]:
    return ["", f"## {title}", "", *table]


def _failures(conversations: Sequence[Conversation]) -> list[str]:
    return [
        f"- `{c.strategy}` {c.scenario} t{t.turn} [{t.tag}] {t.reason} — "
        f"«{t.reply.replace(chr(10), ' ')[:160]}»"
        for c in conversations
        for t in c.turns
        if t.passed is False
    ]


def markdown(summary: dict[str, Any], conversations: Sequence[Conversation], label: str) -> str:
    names = list(summary)
    buckets = sorted({b for s in summary.values() for b in s["by_turn"]}, key=_bucket_start)
    tags = sorted({t for s in summary.values() for t in s["by_tag"]})
    scenarios = list(dict.fromkeys(c.scenario for c in conversations))
    by_turn = [
        [n, *(_pct(summary[n]["by_turn"].get(b)) for b in buckets),
         f"**{_pct(summary[n]['pass_rate'])}**", summary[n]["checks"]]
        for n in names
    ]  # fmt: skip
    cost = [
        [n, f"**{_pct(s['reusable_prefix_share'])}**", s["request_chars_last_turns"], s["calls"],
         _pct(s["cache_read_share"]), s["latency_ms_p50"], s["latency_ms_p95"],
         s["cost_usd_list_price"]]
        for n, s in summary.items()
    ]  # fmt: skip
    lines = [f"# Golden drift run: {label}"]
    lines += _section(
        "Accuracy by turn number",
        _table(["context", *(f"turns {b}" for b in buckets), "all", "checks"], by_turn),
    )
    lines += _section(
        "By check type",
        _table(
            ["context", *tags],
            [[n, *(_pct(summary[n]["by_tag"].get(t)) for t in tags)] for n in names],
        ),
    )
    lines += _section(
        "By scenario",
        _table(
            ["scenario", *names],
            [[sc, *(_pct(summary[n]["by_scenario"].get(sc)) for n in names)] for sc in scenarios],
        ),
    )
    lines += _section(
        "Cost and cache",
        _table(
            ["context", "reusable prefix", "request at the last turn, chars", "calls",
             "CLI cache read", "p50 ms", "p95 ms", "list-price $"],
            cost,
        ),
    )  # fmt: skip
    lines += ["", "## Failed checks", "", *_failures(conversations)]
    errors = [e for s in summary.values() for e in s["errors"]]
    if errors:
        lines += ["", "## Errors", "", *[f"- {e}" for e in errors]]
    return "\n".join(lines) + "\n"
