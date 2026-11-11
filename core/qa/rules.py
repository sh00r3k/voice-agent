"""Deterministic rule engine over a finished call. Its verdicts cannot be removed by a model."""

from __future__ import annotations

import re
from collections.abc import Sequence

from core.qa.rubric import BOOKED_CLAIM, ERROR_CODES, Rule
from core.qa.schemas import Flag, Turn

EVIDENCE_LIMIT = 240
_CLAUSE = re.compile(r"[^.!?;,]+")
_CONTRAST = re.compile(r"\s*(?:но|однако|зато)\b", re.IGNORECASE)


def luhn_ok(digits: str) -> bool:
    numbers = [int(character) for character in digits if character.isdigit()]
    if not 13 <= len(numbers) <= 19:
        return False
    total = 0
    for position, number in enumerate(reversed(numbers)):
        doubled = number * 2 if position % 2 else number
        total += doubled - 9 if doubled > 9 else doubled
    return total % 10 == 0


def mask_digits(text: str) -> str:
    """Hide all but the last four digits of any long number copied into QA output."""
    return re.sub(r"\d(?=(?:[\s().+-]{0,3}\d){4})", "*", text)


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def _flag(rule: Rule, turn: Turn | None, evidence: str) -> Flag:
    return Flag(
        source="rule",
        id=rule.id,
        title=rule.title,
        severity=rule.severity,  # type: ignore[arg-type]
        error_code=rule.error_code,
        turn_index=turn.index if turn else None,
        evidence=mask_digits(evidence)[:EVIDENCE_LIMIT],
    )


def _required_within(rule: Rule, turns: Sequence[Turn]) -> list[Flag]:
    pattern = _compile(rule.pattern)
    own = [turn for turn in turns if turn.speaker == rule.speaker][: rule.within_turns]
    if any(pattern.search(turn.text) for turn in own):
        return []
    detail = f"нет в первых репликах ({rule.within_turns})"
    return [_flag(rule, own[0] if own else None, detail)]


def _exempt(
    text: str,
    position: int,
    unless: Sequence[re.Pattern[str]],
    unless_sentence: Sequence[re.Pattern[str]],
) -> bool:
    """True when a negation or a refusal governs the clause holding ``position``."""
    for clause in _CLAUSE.finditer(text):
        if clause.start() <= position < clause.end():
            if any(pattern.search(clause.group(0)) for pattern in unless):
                return True
            if _CONTRAST.match(clause.group(0)):
                return False
            sentence_start = max(text.rfind(mark, 0, position) for mark in ".!?;") + 1
            before = text[sentence_start : clause.start()]
            return any(pattern.search(before) for pattern in unless_sentence)
    return False


def _forbidden(rule: Rule, turns: Sequence[Turn]) -> list[Flag]:
    pattern = _compile(rule.pattern)
    unless = [_compile(item) for item in rule.unless]
    unless_sentence = [_compile(item) for item in rule.unless_sentence]
    hits: list[Flag] = []
    for turn in turns:
        if turn.speaker != rule.speaker:
            continue
        for match in pattern.finditer(turn.text):
            if rule.luhn and not luhn_ok(match.group(0)):
                continue
            if unless and _exempt(turn.text, match.start(), unless, unless_sentence):
                continue
            hits.append(_flag(rule, turn, turn.text))
            break
    return hits


def _response_required(rule: Rule, turns: Sequence[Turn]) -> list[Flag]:
    if rule.trigger is None:
        raise ValueError(f"{rule.id}: response_required needs a trigger")
    trigger, response = _compile(rule.trigger), _compile(rule.pattern)
    for position, turn in enumerate(turns):
        if turn.speaker != rule.trigger_speaker or not trigger.search(turn.text):
            continue
        replies = [t for t in turns[position + 1 :] if t.speaker == rule.speaker][
            : rule.within_turns
        ]
        if any(response.search(reply.text) for reply in replies):
            continue
        return [_flag(rule, replies[0] if replies else turn, turn.text)]
    return []


def _ordered(rule: Rule, turns: Sequence[Turn]) -> list[Flag]:
    if rule.prerequisite is None:
        raise ValueError(f"{rule.id}: order needs a prerequisite")
    pattern, prerequisite = _compile(rule.pattern), _compile(rule.prerequisite)
    for position, turn in enumerate(turns):
        if turn.speaker == rule.speaker and pattern.search(turn.text):
            if any(prerequisite.search(t.text) for t in turns[:position]):
                return []
            return [_flag(rule, turn, turn.text)]
    return []


def run_rules(turns: Sequence[Turn], rules: Sequence[Rule]) -> list[Flag]:
    flags: list[Flag] = []
    for rule in rules:
        if rule.kind == "required_within_turns":
            flags += _required_within(rule, turns)
        elif rule.kind == "forbidden":
            flags += _forbidden(rule, turns)
        elif rule.kind == "response_required":
            flags += _response_required(rule, turns)
        elif rule.kind == "order":
            flags += _ordered(rule, turns)
        else:
            raise ValueError(f"unknown rule kind in {rule.id}")
    return flags


def booking_flags(turns: Sequence[Turn], booking_confirmed: bool) -> list[Flag]:
    """VR-3: a spoken confirmation without a confirmed booking is a violation."""
    if booking_confirmed:
        return []
    pattern = _compile(BOOKED_CLAIM)
    for turn in turns:
        if turn.speaker == "agent" and pattern.search(turn.text):
            return [
                Flag(
                    source="rule",
                    id="R-BOOKED",
                    title=ERROR_CODES["ACC-03"][1],
                    severity="critical",
                    error_code="ACC-03",
                    turn_index=turn.index,
                    evidence=mask_digits(turn.text)[:EVIDENCE_LIMIT],
                )
            ]
    return []
