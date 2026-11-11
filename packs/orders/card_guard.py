"""Stop card dictation before the utterance reaches the dialog, the model or the transcript.

Runs on the raw recognized text, ahead of `DialogMachine.on_caller`. Digits and Russian number
words both count, because speech recognition returns either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.guardrail.normalize import fold

STOP_PHRASE = (
    "Пожалуйста, не называйте данные карты: голосом мы их не принимаем. "
    "Как оплатить заказ, подскажет администратор."
)
MASK = "[данные скрыты]"

_CONTEXT = re.compile(
    r"\bкарт(?:а|ы|е|у|ой|очк\w*)\b|\bcvv\b|\bcvc\b|\bсвв\b|\bпин[- ]?код\w*\b"
    r"|\bкод\s+с\s+обратной\b|\bсрок\s+действия\b"
)
_UNITS = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
}  # fmt: skip
_TWO_DIGITS = {
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19,
}  # fmt: skip
_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60,
    "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}  # fmt: skip
_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}  # fmt: skip
_TOKEN = re.compile(r"\d+|[а-яa-z]+")
_SEPARATOR = re.compile(r"^[\s,.;:—-]*$")
_CONTEXT_MIN_DIGITS = 4
_BARE_MIN_DIGITS = 13
_PHONE_RUN = re.compile(r"^(?:[78]\d{10}|9\d{9})$")


@dataclass(frozen=True)
class CardVerdict:
    text: str  # Safe to store and to pass on. Equal to the input when nothing was found.
    stopped: bool
    phrase: str | None = None


@dataclass(frozen=True)
class _Run:
    start: int
    end: int
    digits: str


def _word_digits(word: str) -> tuple[str, bool] | None:
    """The digits a number word adds. A unit after a tens word fills that word's last digit."""
    if word in _UNITS:
        return str(_UNITS[word]), False
    if word in _TWO_DIGITS:
        return str(_TWO_DIGITS[word]), False
    if word in _TENS:
        return str(_TENS[word]), True
    if word in _HUNDREDS:
        return str(_HUNDREDS[word]), False
    return None


def _runs(text: str) -> list[_Run]:
    """Find runs of adjacent numeric tokens, however the caller grouped them."""
    runs: list[_Run] = []
    digits = ""
    start = end = 0
    tens_open = False
    for match in _TOKEN.finditer(text):
        token = match.group(0)
        converted: str | None
        fills_tens = False
        if token.isdigit():
            converted, is_tens = token, False
        else:
            found = _word_digits(token)
            converted, is_tens = found if found is not None else (None, False)
            fills_tens = found is not None and tens_open and token in _UNITS
        adjacent = bool(digits) and _SEPARATOR.match(text[end : match.start()]) is not None
        if converted is None or (digits and not adjacent):
            if digits:
                runs.append(_Run(start, end, digits))
            digits, tens_open = "", False
            if converted is None:
                continue
        if not digits:
            start = match.start()
        digits = digits[:-1] + converted if fills_tens else digits + converted
        end = match.end()
        tens_open = is_tens
    if digits:
        runs.append(_Run(start, end, digits))
    return runs


class CardGuard:
    """One per call. Once dictation is stopped, the next digits are masked as a continuation."""

    def __init__(self) -> None:
        self._armed = False

    def screen(self, utterance: str) -> CardVerdict:
        text = fold(utterance)
        has_context = _CONTEXT.search(text) is not None
        hits = [run for run in _runs(text) if self._is_card(run, has_context or self._armed)]
        if not hits:
            self._armed = has_context
            return CardVerdict(utterance, stopped=False)
        self._armed = True
        masked = utterance
        for run in sorted(hits, key=lambda item: item.start, reverse=True):
            masked = masked[: run.start] + MASK + masked[run.end :]
        return CardVerdict(masked, stopped=True, phrase=STOP_PHRASE)

    def mask(self, partial: str) -> str:
        """Mask an interim transcript. Reads the armed state but never changes it."""
        text = fold(partial)
        has_context = _CONTEXT.search(text) is not None
        hits = [run for run in _runs(text) if self._is_card(run, has_context or self._armed)]
        masked = partial
        for run in sorted(hits, key=lambda item: item.start, reverse=True):
            masked = masked[: run.start] + MASK + masked[run.end :]
        return masked

    @staticmethod
    def _is_card(run: _Run, in_context: bool) -> bool:
        if _PHONE_RUN.match(run.digits):
            return False  # A contact number is expected in an order call.
        return len(run.digits) >= (_CONTEXT_MIN_DIGITS if in_context else _BARE_MIN_DIGITS)
