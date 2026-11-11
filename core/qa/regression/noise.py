"""Russian STT noise: the digit and word confusions a phone line actually produces."""

from __future__ import annotations

import random
import re

_WORD_CONFUSIONS: dict[str, str] = {
    "пятнадцать": "пятьдесят",
    "шестнадцать": "шестьдесят",
    "семнадцать": "семьдесят",
    "тринадцать": "тридцать",
    "девятнадцать": "девяносто",
    "двенадцать": "двадцать",
    "пять": "девять",
    "шесть": "семь",
    "записаться": "заказаться",
    "записать": "заказать",
    "отменить": "заменить",
    "перенести": "принести",
    "завтра": "затра",
}
CONFUSIONS: dict[str, str] = {
    **_WORD_CONFUSIONS,
    **{wrong: right for right, wrong in _WORD_CONFUSIONS.items()},
}
_DIGIT_SWAPS = {"3": "8", "8": "3", "5": "6", "6": "5", "1": "7", "7": "1"}
_TOKEN = re.compile(r"\w+", re.UNICODE)


def _corrupt(token: str) -> str | None:
    if token.isdigit():
        for position, digit in enumerate(token):
            if digit in _DIGIT_SWAPS:
                return f"{token[:position]}{_DIGIT_SWAPS[digit]}{token[position + 1:]}"
        return None
    replacement = CONFUSIONS.get(token.lower())
    if replacement is None:
        return None
    return replacement.capitalize() if token[0].isupper() else replacement


def apply_noise(text: str, seed: int, rate: float = 0.5) -> str:
    """Corrupt words with probability ``rate``, always at least one when any can be."""
    rng = random.Random(seed)
    tokens = list(_TOKEN.finditer(text))
    candidates = [match for match in tokens if _corrupt(match.group(0)) is not None]
    if not candidates:
        return text
    chosen = {match.start() for match in candidates if rng.random() < rate}
    if not chosen:
        chosen = {rng.choice(candidates).start()}

    def replace(match: re.Match[str]) -> str:
        if match.start() not in chosen:
            return match.group(0)
        return _corrupt(match.group(0)) or match.group(0)

    return _TOKEN.sub(replace, text)
