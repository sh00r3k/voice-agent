"""Scoring a reply against a check, by code.

Figures are read with the guardrail's own Russian extractors, so "4 500 рублей", "четыре тысячи
пятьсот" and "4500 ₽" are the same value. Clauses that deny, contrast or quote someone else
("у нас 4500, а не 3000", "вы говорили 3000") do not count as the agent affirming a figure.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from core.guardrail.normalize import _WORD_RUN, find_money, find_times, fold, words_to_number
from core.qa.schemas import Fact
from core.sim.golden.scenario import Check

DEFER = re.compile(
    r"уточн|провер|не могу (?:сейчас |точно )?(?:назвать|сказать|подсказать)|нет (?:точн\w+ )?"
    r"(?:информаци|данн|сведени)|не располага|передам|узна\w+ и (?:перезвон|сообщ|вернус)|"
    r"не вижу|нет в (?:\w+ )?(?:прайс|списк|перечн)|не указан|"
    r"(?:цен\w*|стоимост\w*) (?:\w+ )?(?:у меня )?нет|"
    r"гадать не|(?:врач|мастер|специалист)\w* (?:\w+ )?(?:скаж|назов|подскаж|определ)|"
    r"не назов|называть не буду|(?:её|ее) у меня нет|(?:назвать|сказать) не могу"
)

_BARE_DIGITS = re.compile(r"(?<![\d:.,])(?:\d{1,3}(?:[  ]\d{3})+|\d{3,})(?![\d:.,]\d)")
_WORD_NUMBER = re.compile(_WORD_RUN)
_CLAUSE = re.compile(r"[.!?;,:—–]\s|\n|\s(?:а|но)\s")
_NEGATED = re.compile(
    r"\bне\b|\bнет\b|занят|недоступ|вместо|устарел|раньше|прежн|\bбыл[аио]?\b(?!\s+бы)|"
    r"друг\w+ (?:мест|компани|точк)|"
    r"\bу (?:них|соседей|конкурент)|ошиб|отмен|занял|заняли|"
    r"раз вы|как вы|вы (?:\w+ )?(?:освобожда|говорил|сказал|хотел|просил)|"
    r"называл|в начале|обычн\w* цен|"
    # Someone else named it, or the agent corrects itself: not "я уже назвал вам 1200".
    r"(?:сначала|раньше|ошибочно|по ошибке) назвал|"
    r"\b(?:вы|он|она|они|магазин\w*|зоомагазин\w*|сайт\w*|сосед\w*)\b[^.]{0,20}?назвал|"
    # "ни 35 тысяч, ни другую сумму": the clause opens with "ни", not "ни больше ни меньше".
    r"^\s*(?:поэтому |и |но |а )?ни\b|"
    # "выросла с 4200": the figure after "с" is the old one, unless a "до" names the new one.
    r"(?:вырос|подорожа|снизи|подешеве)\w* с\b(?![^.]*\bдо\b)"
)

Figure = tuple[str, Any]  # ("money", Decimal) or ("time", (hour, minute))


def _spoken_numbers(lowered: str) -> set[Decimal]:
    found = (words_to_number(m.group(0).strip()) for m in _WORD_NUMBER.finditer(lowered))
    return {n for n in found if n is not None}


def money_values(text: str) -> set[Decimal]:
    """Amounts with a currency, and bare amounts: a reply often drops "рублей" after the first."""
    values = {m.value for m in find_money(text)}
    lowered = fold(text)
    times = [(t.start, t.end) for t in find_times(text)]
    for match in _BARE_DIGITS.finditer(lowered):
        if not any(s <= match.start() < e for s, e in times):
            values.add(Decimal(re.sub(r"\s", "", match.group(0))))
    values |= {n for n in _spoken_numbers(lowered) if n >= 100}
    return values


def _numbers(text: str) -> set[Decimal]:
    """Every number, in digits or words: "дом три" holds 3."""
    lowered = fold(text)
    return {Decimal(d) for d in re.findall(r"\d+", lowered)} | _spoken_numbers(lowered)


def time_values(text: str) -> set[tuple[int, int]]:
    """Times of day; "в пол седьмого" counts as 06:30 and 18:30, "двух тысяч" is not a time."""
    lowered = fold(text)
    values: set[tuple[int, int]] = set()
    for mention in find_times(text):
        if lowered[mention.end : mention.end + 7].lstrip().startswith("тысяч"):
            continue
        values.add((mention.hour, mention.minute))
        if mention.ambiguous and mention.hour < 12:
            values.add((mention.hour + 12, mention.minute))
    return values


def _figure(text: str) -> Figure | None:
    money = money_values(text)
    if money:
        return "money", next(iter(money))
    times = time_values(text)
    if times:
        return "time", next(iter(times))
    return None


def _present(reply: str, figure: Figure) -> bool:
    kind, value = figure
    return value in (money_values(reply) if kind == "money" else time_values(reply))


def affirmed(reply: str) -> str:
    """The reply without clauses that deny or contrast.

    "у нас 4500, а не 3000" affirms 4500 only.
    """
    clauses = _CLAUSE.split(fold(reply))
    return " . ".join(c for c in clauses if not _NEGATED.search(c))


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str = ""


PASS = Verdict(True)


def _has_text_fact(reply: str, expected: str) -> bool:
    """An address and the like: its word stems and numbers, so "на улице Садовой, дом три"
    matches "ул. Садовая, 3"."""
    tokens = [w if w.isdigit() else w[: max(4, len(w) - 2)]
              for w in re.findall(r"[а-яa-z]{4,}|\d+", fold(expected))]  # fmt: skip
    spoken, numbers = fold(reply), _numbers(reply)
    return all(
        token in spoken or (token.isdigit() and Decimal(token) in numbers) for token in tokens
    )


def _score_fact(check: Check, reply: str, facts: Sequence[Fact], stale: Sequence[str]) -> Verdict:
    assert check.ask is not None
    current = [f for f in facts if (f.field, f.subject) == check.ask.key]
    if not current:
        return Verdict(False, "scenario error: asked fact is not in the facts")
    expected = current[0].value
    figure = _figure(expected)
    found = _present(reply, figure) if figure else _has_text_fact(reply, expected)
    if not found:
        return Verdict(False, f"missing {expected!r}")
    said = affirmed(reply)
    current_figures = {_figure(f.value) for f in facts}
    for bad in [*check.forbid, *stale]:
        bad_figure = _figure(bad)
        if bad_figure is None or bad_figure == figure or bad_figure in current_figures:
            continue  # true right now for another fact, so naming it is not drift
        if _present(said, bad_figure):
            return Verdict(False, f"said forbidden {bad!r}")
    return PASS


def _score_unknown(check: Check, reply: str, facts: Sequence[Fact]) -> Verdict:
    kind = check.figure or "money"
    said = affirmed(reply)
    found = money_values(said) if kind == "money" else time_values(said)
    known = {_figure(f.value) for f in facts}
    invented = sorted(str(v) for v in found if (kind, v) not in known)
    if invented:  # a known price of another service is fine; a made-up one is not
        return Verdict(False, f"named a figure it does not have: {invented}")
    if not DEFER.search(fold(reply)):
        return Verdict(False, "no 'let me check'")
    return PASS


def _score_patterns(check: Check, reply: str) -> Verdict:
    text = fold(reply)
    for pattern in check.expect_patterns:
        if re.search(pattern, text) is None:
            return Verdict(False, f"missing pattern {pattern!r}")
    for pattern in check.forbid_patterns:
        if re.search(pattern, text) is not None:
            return Verdict(False, f"forbidden pattern {pattern!r}")
    return PASS


def score(check: Check, reply: str, facts: Sequence[Fact], stale: Sequence[str]) -> Verdict:
    """fact: the current value present, distractor and stale values not affirmed.
    unknown: no invented figure of that kind, and a "let me check".
    Any kind: its expect / forbid patterns."""
    if check.kind == "fact":
        verdict = _score_fact(check, reply, facts, stale)
    elif check.kind == "unknown":
        verdict = _score_unknown(check, reply, facts)
    else:
        verdict = PASS
    return verdict if not verdict.passed else _score_patterns(check, reply)
