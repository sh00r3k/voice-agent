"""Compare the agent's claims with the client's data. The comparison is plain code (VR-2)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from core.qa.schemas import AgentClaim, CheckedClaim, Fact, FactCheckResult

# A separator group needs exactly three digits after it, so "2026 12" stays two numbers.
_MONEY = re.compile(r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")
_NUMBER = re.compile(r"\d+")
_ADDRESS_NOISE = frozenset({"г", "город", "ул", "улица", "д", "дом", "пр", "проспект", "офис"})
_CHECKABLE = frozenset({"price", "address", "hours", "slot", "phone", "booking_status"})
_BOOKED = frozenset({"подтверждена", "записан", "записаны", "оформлена", "да"})


def parse_money(text: str) -> float | None:
    match = _MONEY.search(text)
    if match is None:
        return None
    return float(re.sub(r"[  ]", "", match.group(0)).replace(",", "."))


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^а-яёa-z0-9]+", " ", text.lower()).split())


def _numbers(text: str) -> list[int]:
    """Numbers in order, with ":00" minutes dropped, so "9:00" equals "с 9"."""
    return [int(number) for number in _NUMBER.findall(re.sub(r"[:.]00\b", "", text))]


def _phone(text: str) -> str:
    return re.sub(r"\D", "", text)[-10:]


def _same(field: str, stated: str, actual: str) -> bool | None:
    """True or False when comparable, None when the claim cannot be parsed."""
    if field == "price":
        said, real = parse_money(stated), parse_money(actual)
        return None if said is None or real is None else abs(said - real) < 0.01
    if field in ("hours", "slot"):
        said_numbers, real_numbers = _numbers(stated), _numbers(actual)
        return None if not said_numbers or not real_numbers else said_numbers == real_numbers
    if field == "phone":
        said_phone, real_phone = _phone(stated), _phone(actual)
        return None if len(said_phone) < 10 else said_phone == real_phone
    if field == "booking_status":
        said_words, real_words = set(_normalize(stated).split()), set(_normalize(actual).split())
        return bool(said_words & _BOOKED) == bool(real_words & _BOOKED)
    said_tokens = set(_normalize(stated).split()) - _ADDRESS_NOISE
    real_tokens = set(_normalize(actual).split()) - _ADDRESS_NOISE
    if not said_tokens:
        return None
    return said_tokens <= real_tokens or real_tokens <= said_tokens


def _subject_matches(claim: AgentClaim, fact: Fact) -> bool:
    if fact.subject is None or claim.subject is None:
        return True
    said, known = _normalize(claim.subject), _normalize(fact.subject)
    return bool(said) and (said in known or known in said)


def check_claim(claim: AgentClaim, facts: Sequence[Fact]) -> CheckedClaim:
    if claim.field not in _CHECKABLE:
        return CheckedClaim(claim=claim, source_value=None, verdict="unverifiable", note="other")
    candidates = [
        fact for fact in facts if fact.field == claim.field and _subject_matches(claim, fact)
    ]
    if not candidates:
        return CheckedClaim(claim=claim, source_value=None, verdict="unsourced")
    outcomes = [_same(claim.field, claim.value, fact.value) for fact in candidates]
    shown = "; ".join(fact.value for fact in candidates)
    if any(outcome is True for outcome in outcomes):
        return CheckedClaim(claim=claim, source_value=shown, verdict="match")
    if any(outcome is None for outcome in outcomes):
        return CheckedClaim(claim=claim, source_value=shown, verdict="unverifiable")
    # Without a subject the claim may refer to a value the source does not list separately.
    if claim.subject is None and len(candidates) > 1:
        return CheckedClaim(claim=claim, source_value=shown, verdict="unverifiable")
    return CheckedClaim(claim=claim, source_value=shown, verdict="mismatch")


def fact_check(claims: Sequence[AgentClaim], facts: Sequence[Fact]) -> FactCheckResult:
    return FactCheckResult(checked=[check_claim(claim, facts) for claim in claims])
