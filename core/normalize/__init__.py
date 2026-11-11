"""Single normalizer for phones, dates and times heard in a call."""

from __future__ import annotations

import re
from datetime import date, time, timedelta

_MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
_RELATIVE = {"сегодня": 0, "завтра": 1, "послезавтра": 2}
_DATE = re.compile(r"\b(\d{1,2})\s+([а-я]+)\b")
_TIME = re.compile(r"\b(\d{1,2})(?:[:.](\d{2})|\s+(\d{2}))?\b")


def normalize_phone(text: str) -> str | None:
    """Return a Russian number as E.164, or None if it is not a complete number."""
    digits = re.sub(r"\D", "", text)
    if len(digits) == 10:
        digits = "7" + digits
    elif len(digits) == 11 and digits[0] == "8":
        digits = "7" + digits[1:]
    if len(digits) != 11 or digits[0] != "7":
        return None
    return "+" + digits


def normalize_date(text: str, today: date) -> date | None:
    """Parse a relative word or 'day month'. A past date moves to next year."""
    lowered = text.lower().replace("ё", "е")
    for word, offset in _RELATIVE.items():
        if re.search(rf"\b{word}\b", lowered):
            return today + timedelta(days=offset)
    for day_text, month_text in _DATE.findall(lowered):
        month = _MONTHS.get(month_text)
        if month is None:
            continue
        try:
            candidate = date(today.year, month, int(day_text))
            return candidate if candidate >= today else date(today.year + 1, month, int(day_text))
        except ValueError:
            return None
    return None


def normalize_time(text: str) -> time | None:
    match = _TIME.search(text)
    if match is None:
        return None
    hour, minute = int(match.group(1)), int(match.group(2) or match.group(3) or 0)
    return time(hour, minute) if hour < 24 and minute < 60 else None
