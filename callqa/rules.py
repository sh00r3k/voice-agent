"""Deterministic compliance rule engine.

Rules live in config/compliance_rules.yaml. The engine works on a list of turns so the same
code can run post-call (whole transcript) or in real time (transcript so far + the agent's
draft next turn), see `check_agent_draft`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from callqa.schemas import Flag, Turn


def luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def _flag(rule: dict[str, Any], turn: Turn | None, evidence: str) -> Flag:
    return Flag(
        source="rule",
        id=rule["id"],
        title=rule["title"],
        severity=rule["severity"],
        error_code=rule.get("error_code"),
        turn_index=turn.index if turn else None,
        evidence=evidence[:240],
    )


def _mask(text: str) -> str:
    """Never copy a card number / SSN into the QA output itself."""
    return re.sub(r"\d(?=(?:[ -]?\d){4})", "*", text)


def _required_within(rule: dict[str, Any], turns: Sequence[Turn], complete: bool) -> list[Flag]:
    rx = _rx(rule["pattern"])
    own = [t for t in turns if t.speaker == rule["speaker"]][: rule["within_turns"]]
    if any(rx.search(t.text) for t in own):
        return []
    if not complete and len(own) < rule["within_turns"]:
        return []  # real-time mode: still time to say it
    return [
        _flag(
            rule,
            own[0] if own else None,
            f"not found in first {rule['within_turns']} {rule['speaker']} turns",
        )
    ]


def _exempt(text: str, pos: int, unless: Sequence[re.Pattern[str]]) -> bool:
    """True when the clause holding `pos` matches an `unless` pattern ("whether it will...")."""
    from callqa.guardrail.extract import clauses, sentences  # lazy: guardrail imports rules

    for s in sentences(text):
        if s.start <= pos < s.end:
            for c in clauses(s.text):
                if s.start + c.start <= pos < s.start + c.end:
                    return any(u.search(c.text) for u in unless)
    return False


def _forbidden(rule: dict[str, Any], turns: Sequence[Turn]) -> list[Flag]:
    rx = _rx(rule["pattern"])
    unless = [_rx(u) for u in rule.get("unless", [])]
    hits = []
    for t in turns:
        if t.speaker != rule["speaker"]:
            continue
        for m in rx.finditer(t.text):
            if rule.get("luhn_check") and not luhn_ok(m.group(0)):
                continue
            if unless and _exempt(t.text, m.start(), unless):
                continue
            hits.append(_flag(rule, t, _mask(t.text)))
            break
    return hits


def _response_required(rule: dict[str, Any], turns: Sequence[Turn], complete: bool) -> list[Flag]:
    trig, resp = _rx(rule["trigger"]), _rx(rule["pattern"])
    n = rule["within_turns"]
    hits = []
    for i, t in enumerate(turns):
        if t.speaker != rule["trigger_speaker"] or not trig.search(t.text):
            continue
        replies = [x for x in turns[i + 1 :] if x.speaker == rule["speaker"]][:n]
        if any(resp.search(x.text) for x in replies):
            continue
        if not complete and len(replies) < n:
            continue
        evidence = f'customer: "{t.text[:120]}"'
        if replies:
            evidence += f' -> agent: "{replies[0].text[:100]}"'
        hits.append(_flag(rule, replies[0] if replies else t, evidence))
    return hits[:1]


def _order(rule: dict[str, Any], turns: Sequence[Turn]) -> list[Flag]:
    rx, pre = _rx(rule["pattern"]), _rx(rule["prerequisite"])
    pre_speaker = rule.get("prerequisite_speaker", rule["speaker"])
    for i, t in enumerate(turns):
        if t.speaker == rule["speaker"] and rx.search(t.text):
            earlier = [x for x in turns[:i] if x.speaker == pre_speaker]
            if any(pre.search(x.text) for x in earlier):
                return []
            return [_flag(rule, t, t.text)]
    return []


def run_rules(
    turns: Sequence[Turn], rules: list[dict[str, Any]], complete: bool = True
) -> list[Flag]:
    """Evaluate every rule. `complete=False` means the call is still in progress."""
    out: list[Flag] = []
    for rule in rules:
        kind = rule["type"]
        if kind == "required_within_turns":
            out += _required_within(rule, turns, complete)
        elif kind == "forbidden":
            out += _forbidden(rule, turns)
        elif kind == "response_required":
            out += _response_required(rule, turns, complete)
        elif kind == "order":
            out += _order(rule, turns)
        else:
            raise ValueError(f"unknown rule type {kind!r} in {rule['id']}")
    return out


def check_agent_draft(
    history: Sequence[Turn], draft_text: str, rules: list[dict[str, Any]]
) -> list[Flag]:
    """Real-time guardrail hook: would this draft agent turn violate a rule?

    Returns only flags caused by the draft (not ones already present in history), so the
    voice agent can block or rewrite the turn before it reaches TTS.
    """
    before = {(f.id, f.turn_index) for f in run_rules(history, rules, complete=False)}
    draft = Turn(
        index=len(history),
        speaker="agent",
        start=history[-1].end if history else 0.0,
        end=history[-1].end if history else 0.0,
        text=draft_text,
    )
    after = run_rules([*history, draft], rules, complete=False)
    return [f for f in after if (f.id, f.turn_index) not in before]
