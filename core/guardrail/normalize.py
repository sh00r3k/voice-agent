"""Russian normalization used by the guardrail: money, times, dates, phones in text and speech.

Extends core.normalize (M2) to the forms a model or a caller actually produces: case-inflected
numerals, "пол третьего", relative dates and dictated phone numbers. Regex and small lookup
tables only, compiled at import, so the hot path stays in single milliseconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from core.normalize import normalize_phone

_FORMS: dict[int, tuple[str, ...]] = {
    0: ("ноль", "нуль", "ноля", "нуля"),
    1: ("один", "одна", "одно", "одного", "одной", "одному", "одним", "одну", "одном"),
    2: ("два", "две", "двух", "двум", "двумя"),
    3: ("три", "трех", "трем", "тремя"),
    4: ("четыре", "четырех", "четырем", "четырьмя"),
    5: ("пять", "пяти", "пятью"),
    6: ("шесть", "шести", "шестью"),
    7: ("семь", "семи", "семью"),
    8: ("восемь", "восьми", "восемью"),
    9: ("девять", "девяти", "девятью"),
    10: ("десять", "десяти", "десятью"),
    11: ("одиннадцать", "одиннадцати"),
    12: ("двенадцать", "двенадцати"),
    13: ("тринадцать", "тринадцати"),
    14: ("четырнадцать", "четырнадцати"),
    15: ("пятнадцать", "пятнадцати"),
    16: ("шестнадцать", "шестнадцати"),
    17: ("семнадцать", "семнадцати"),
    18: ("восемнадцать", "восемнадцати"),
    19: ("девятнадцать", "девятнадцати"),
    20: ("двадцать", "двадцати"),
    30: ("тридцать", "тридцати"),
    40: ("сорок", "сорока"),
    50: ("пятьдесят", "пятидесяти"),
    60: ("шестьдесят", "шестидесяти"),
    70: ("семьдесят", "семидесяти"),
    80: ("восемьдесят", "восьмидесяти"),
    90: ("девяносто", "девяноста"),
    100: ("сто", "ста"),
    200: ("двести", "двухсот", "двумстам"),
    300: ("триста", "трехсот", "тремстам"),
    400: ("четыреста", "четырехсот", "четыремстам"),
    500: ("пятьсот", "пятисот", "пятистам"),
    600: ("шестьсот", "шестисот", "шестистам"),
    700: ("семьсот", "семисот", "семистам"),
    800: ("восемьсот", "восьмисот", "восьмистам"),
    900: ("девятьсот", "девятисот", "девятистам"),
}
_WORDS: dict[str, int] = {form: value for value, forms in _FORMS.items() for form in forms}
_SCALES: dict[str, int] = {
    **dict.fromkeys(("тысяча", "тысячи", "тысяч", "тысячу", "тысячам", "тысячами"), 1000),
    **dict.fromkeys(("миллион", "миллиона", "миллионов"), 1_000_000),
}
_HALF_FORMS = ("полторы", "полтора", "полутора")
_ORDINALS: dict[str, int] = {
    "первого": 1, "второго": 2, "третьего": 3, "четвертого": 4, "пятого": 5, "шестого": 6,
    "седьмого": 7, "восьмого": 8, "девятого": 9, "десятого": 10, "одиннадцатого": 11,
    "двенадцатого": 12, "тринадцатого": 13, "четырнадцатого": 14, "пятнадцатого": 15,
    "шестнадцатого": 16, "семнадцатого": 17, "восемнадцатого": 18, "девятнадцатого": 19,
    "двадцатого": 20, "тридцатого": 30,
}  # fmt: skip
_MONTHS: dict[str, int] = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6, "июля": 7,
    "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}  # fmt: skip
_WEEKDAYS: dict[str, int] = {
    "понедельник": 0, "вторник": 1, "среду": 2, "среда": 2, "четверг": 3, "пятницу": 4,
    "пятница": 4, "субботу": 5, "суббота": 5, "воскресенье": 6,
}  # fmt: skip
_RELATIVE: dict[str, int] = {"сегодня": 0, "завтра": 1, "послезавтра": 2}


def _alt(words: object) -> str:
    return "|".join(sorted(words, key=len, reverse=True))  # type: ignore[call-overload]


def fold(text: str) -> str:
    """Lowercase and fold ё, which keeps the same length so spans stay valid."""
    return text.lower().replace("ё", "е")


_NUM_WORD = _alt([*_WORDS, *_SCALES, *_HALF_FORMS])
# A word boundary, not "space or end": a sentence-final dot must not cut the number short.
_WORD_RUN = rf"(?:\b(?:{_NUM_WORD})\b\s*)+"
_DIGITS = r"\d{1,3}(?:[  ]\d{3})+|\d+"
_CURRENCY = r"(?:₽|руб(?:л\w*)?\.?|р\.)"
_MONEY_DIGIT = re.compile(
    rf"(?<![\d.,-])(?P<num>{_DIGITS})(?:[.,](?P<dec>\d{{1,2}}))?\s*"
    r"(?P<scale>тыс(?:\.|\w*)|млн\.?)?\s*" + _CURRENCY + r"(?![а-я])"
)
_MONEY_WORD = re.compile(rf"\b(?P<run>{_WORD_RUN})\s*{_CURRENCY}(?![а-я])")
_SCALE = r"(?:тыс(?:\.|\w*)|млн\.?)"
_FILLER = r"(?:(?:она|он|оно|они|это|всего|примерно|около|порядка|лишь|только|ровно|от)\s+)*"
_PRICE_CUE = (
    r"(?:стоит|стоят|стоимость(?:\s*[:—-])?|цена(?:\s*[:—-])?|обойд\w+(?:\s+в)?)\s+" + _FILLER
)
_BARE_DIGIT = re.compile(rf"\b{_PRICE_CUE}(?P<num>{_DIGITS})\b(?![.,:]\d)")
_BARE_WORD = re.compile(rf"\b{_PRICE_CUE}(?P<run>{_WORD_RUN})")
# Words after a bare number that make it a duration, a date or a quantity rather than a price.
_NOT_A_PRICE = (
    r"(?!\s*(?:мин|сек|час|сут|дн|ден|нед|мес|год|лет|раз|сеанс|процед|визит|прием|посещ|челов"
    r"|чел\b|штук|шт\b|км\b|см\b|мм\b|мг\b|мл\b|кг\b|г\b|%|процент|этаж|кабинет|утра|вечера"
    r"|ночи|дня|января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября"
    r"|декабря))"
)
_ZA = r"\bза\s+(?:(?:всего|примерно|около|порядка|лишь|только)\s+)*"
_FOR_DIGIT = re.compile(
    rf"{_ZA}(?P<num>{_DIGITS})\b(?![.,:]\d)(?:\s*(?P<scale>{_SCALE}))?{_NOT_A_PRICE}"
)
_FOR_WORD = re.compile(rf"{_ZA}(?P<run>{_WORD_RUN}){_NOT_A_PRICE}")
_FROM_TO_DIGIT = re.compile(
    rf"\b(?:от|до)\s+(?P<num>{_DIGITS})\b(?![.,:]\d)(?:\s*(?P<scale>{_SCALE}))?{_NOT_A_PRICE}"
)
_FROM_TO_WORD = re.compile(rf"\b(?:от|до)\s+(?P<run>{_WORD_RUN}){_NOT_A_PRICE}")
_NUM_OR_RUN = rf"(?:{_DIGITS}|{_WORD_RUN})"
_RANGE = re.compile(
    rf"\bот\s+(?P<low>{_NUM_OR_RUN})\s*до\s+(?P<high>{_NUM_OR_RUN})\s*"
    rf"(?P<scale>{_SCALE})?\s*{_CURRENCY}(?![а-я])"
)
# A bare amount right after a service name, closing the clause: "Чистка тысячу."
_AFTER_NAME = re.compile(
    rf"\s*[—:-]?\s*(?:(?P<num>{_DIGITS})\b(?![.,:]\d)|(?P<run>{_WORD_RUN}))\s*(?=[.!?,;]|$)"
)
_FROM_TO_MIN = Decimal(100)  # Below this "от 9 до 21" is opening hours, not a price.


def words_to_number(phrase: str) -> Decimal | None:
    """'две тысячи пятьсот' -> 2500, 'полторы тысячи' -> 1500. None if not a number."""
    tokens = fold(phrase).split()
    if not tokens:
        return None
    total, current = Decimal(0), Decimal(0)
    pending_half = False
    for token in tokens:
        if token in _HALF_FORMS:
            pending_half = True
        elif token in _WORDS:
            current += _WORDS[token]
        elif token in _SCALES:
            scale = _SCALES[token]
            if pending_half:
                total += Decimal(scale) * Decimal("1.5")
                pending_half = False
            else:
                total += max(current, Decimal(1)) * scale
            current = Decimal(0)
        else:
            return None
    if pending_half:
        return None
    return total + current


@dataclass(frozen=True)
class Money:
    start: int
    end: int
    value: Decimal
    text: str


_BARE_PATTERNS: tuple[tuple[re.Pattern[str], bool, Decimal], ...] = (
    (_BARE_DIGIT, True, Decimal(0)),
    (_BARE_WORD, False, Decimal(0)),
    (_FOR_DIGIT, True, Decimal(0)),
    (_FOR_WORD, False, Decimal(0)),
    (_FROM_TO_DIGIT, True, _FROM_TO_MIN),
    (_FROM_TO_WORD, False, _FROM_TO_MIN),
)


def _digit_value(num: str, dec: str | None, scale: str | None) -> Decimal:
    value = Decimal(re.sub(r"[  ]", "", num))
    if dec:
        value += Decimal(dec) / (10 ** len(dec))
    if scale:
        value *= 1000 if scale.startswith("тыс") else 1_000_000
    return value


def find_money(text: str) -> list[Money]:
    lowered = fold(text)
    found: list[Money] = []
    for match in _MONEY_DIGIT.finditer(lowered):
        value = _digit_value(match["num"], match["dec"], match["scale"])
        found.append(Money(match.start(), match.end(), value, text[match.start() : match.end()]))
    for match in _MONEY_WORD.finditer(lowered):
        number = words_to_number(match["run"])
        if number is not None:
            found.append(
                Money(match.start(), match.end(), number, text[match.start() : match.end()])
            )
    for pattern, is_digit, floor in _BARE_PATTERNS:
        for match in pattern.finditer(lowered):
            group = "num" if is_digit else "run"
            start, end = _trimmed_span(lowered, match, group)
            scale = match.groupdict().get("scale")
            bare = (
                _digit_value(match["num"], None, scale)
                if is_digit
                else words_to_number(match["run"])
            )
            if bare is None or bare < floor or any(m.start <= start < m.end for m in found):
                continue
            found.append(Money(start, end, bare, text[start:end]))
    _add_range_floors(text, lowered, found)
    return sorted(found, key=lambda money: money.start)


def _trimmed_span(lowered: str, match: re.Match[str], group: str) -> tuple[int, int]:
    """The span of a bare number without the space the word run swallows after it."""
    start = match.start(group)
    return start, start + len(lowered[start : match.end(group)].rstrip())


def _range_value(token: str, scale: str | None) -> Decimal | None:
    stripped = token.strip()
    if stripped[:1].isdigit():
        return _digit_value(stripped, None, scale)
    number = words_to_number(stripped)
    if number is None or scale is None:
        return number
    return number * (1000 if scale.startswith("тыс") else 1_000_000)


def _add_range_floors(text: str, lowered: str, found: list[Money]) -> None:
    """In "от двух до трёх тысяч рублей" the lower bound takes the scale of the upper one."""
    for match in _RANGE.finditer(lowered):
        low = _range_value(match["low"], None)
        high = _range_value(match["high"], match["scale"])
        if low is None or high is None:
            continue
        if low < 1000 <= high:
            low *= 1_000_000 if high >= 1_000_000 else 1000
        start, end = _trimmed_span(lowered, match, "low")
        if not any(m.start <= start < m.end for m in found):
            found.append(Money(start, end, low, text[start:end]))


def amount_after_name(text: str, position: int) -> Money | None:
    """A bare amount that follows a service name and closes the clause."""
    lowered = fold(text)
    match = _AFTER_NAME.match(lowered, position)
    if match is None:
        return None
    group = "num" if match["num"] else "run"
    value = (
        _digit_value(match["num"], None, None)
        if match["num"]
        else words_to_number(match["run"])
    )
    if value is None:
        return None
    start, end = _trimmed_span(lowered, match, group)
    return Money(start, end, value, text[start:end])


def _plural_rub(value: Decimal) -> str:
    whole = int(value)
    if whole % 100 in (11, 12, 13, 14):
        return "рублей"
    return {1: "рубль", 2: "рубля", 3: "рубля", 4: "рубля"}.get(whole % 10, "рублей")


def format_rub(value: Decimal) -> str:
    whole = f"{int(value):,}".replace(",", " ")
    fraction = value - int(value)
    if fraction:
        return f"{whole},{int(fraction * 100):02d} рубля"
    return f"{whole} {_plural_rub(value)}"


@dataclass(frozen=True)
class TimeMention:
    start: int
    end: int
    hour: int
    minute: int
    ambiguous: bool  # Without a day-part word "в три" can mean 03:00 or 15:00.

    def candidates(self) -> tuple[tuple[int, int], ...]:
        if self.ambiguous and self.hour < 12:
            return ((self.hour, self.minute), (self.hour + 12, self.minute))
        return ((self.hour, self.minute),)


_ORD_ALT = _alt(_ORDINALS)
_CARD_ALT = _alt(w for w, v in _WORDS.items() if v <= 59)
_PRE = r"(?:в|к|на|с|до|около|после)"
_T_DIGIT = re.compile(
    rf"(?P<pre>\b{_PRE}\s+)?(?<![\d.:])(?P<h>[01]?\d|2[0-3])(?P<sep>[:.])(?P<m>[0-5]\d)(?![.:]?\d)"
)
_T_HALF = re.compile(rf"\b(?:пол[\s-]?|половин[аеуы]\s+)(?P<o>{_ORD_ALT})\b")
_T_QUARTER = re.compile(rf"\bчетверть\s+(?P<o>{_ORD_ALT})\b")
_T_WITHOUT = re.compile(
    rf"\bбез\s+(?P<m>четверти|{_CARD_ALT}|\d{{1,2}})\s+(?:минут\s+)?(?P<h>{_CARD_ALT}|\d{{1,2}})\b"
)
_T_HOUR = re.compile(
    rf"\b{_PRE}\s+(?P<h>\d{{1,2}}|{_CARD_ALT})(?:\s+(?P<m>\d{{2}}|{_CARD_ALT}))?"
    r"(?:\s+час\w*)?(?:\s+(?P<part>утра|дня|вечера|ночи))?(?!\w|[:.]\d)"
)


def _number(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return _WORDS.get(token)


def _apply_day_part(hour: int, part: str | None) -> int:
    if part in ("дня", "вечера") and hour < 12:
        return hour + 12
    if part in ("утра", "ночи") and hour == 12:
        return 0
    return hour


def find_times(text: str) -> list[TimeMention]:
    lowered = fold(text)
    found: list[TimeMention] = []
    taken: list[tuple[int, int]] = []

    def add(start: int, end: int, hour: int, minute: int, ambiguous: bool) -> None:
        if hour > 23 or minute > 59 or any(a < end and start < b for a, b in taken):
            return
        taken.append((start, end))
        found.append(TimeMention(start, end, hour, minute, ambiguous))

    for match in _T_DIGIT.finditer(lowered):
        if match["sep"] == "." and match["pre"] is None:
            continue
        add(match.start("h"), match.end(), int(match["h"]), int(match["m"]), False)
    for match in _T_HALF.finditer(lowered):
        hour = (_ORDINALS[match["o"]] - 1) or 12
        add(match.start(), match.end(), hour, 30, True)
    for match in _T_QUARTER.finditer(lowered):
        hour = (_ORDINALS[match["o"]] - 1) or 12
        add(match.start(), match.end(), hour, 15, True)
    for match in _T_WITHOUT.finditer(lowered):
        minutes = 15 if match["m"] == "четверти" else _number(match["m"])
        hour_value = _number(match["h"])
        if minutes is None or hour_value is None or not 0 < minutes < 60:
            continue
        add(match.start(), match.end(), (hour_value - 1) or 12, 60 - minutes, True)
    for match in _T_HOUR.finditer(lowered):
        hour_value = _number(match["h"])
        if hour_value is None:
            continue
        minute = _number(match["m"]) if match["m"] else 0
        if minute is None:
            continue
        part = match["part"]
        hour = _apply_day_part(hour_value, part)
        add(match.start("h"), match.end(), hour, minute, part is None)
    return sorted(found, key=lambda mention: mention.start)


@dataclass(frozen=True)
class DateMention:
    start: int
    end: int
    value: date


_DAY = rf"\d{{1,2}}|(?:(?:двадцать|тридцать)\s+)?(?:{_ORD_ALT})"
_D_FULL = re.compile(r"\b(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?P<y>\d{4})\b")
_D_MONTH = re.compile(rf"\b(?P<d>{_DAY})\s+(?P<mon>{_alt(_MONTHS)})(?:\s+(?P<y>\d{{4}}))?\b")
_D_BARE = re.compile(rf"\b(?:на\s+|к\s+)?(?P<d>(?:(?:двадцать|тридцать)\s+)?(?:{_ORD_ALT}))\b")
_D_REL = re.compile(rf"\b(?P<w>{_alt(_RELATIVE)})\b")
_D_WEEK = re.compile(rf"\b(?P<w>{_alt(_WEEKDAYS)})\b")
# "пол третьего" names an hour, not the third day of the month.
_TIME_WORD_BEFORE = re.compile(r"(?:\bпол|\bполовин[аеуы]|\bчетверть|\bбез\s+\S+)[\s-]*$")


def _day_number(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    parts = token.split()
    if len(parts) == 2:
        tens, ones = _WORDS.get(parts[0]), _ORDINALS.get(parts[1])
        return None if tens is None or ones is None else tens + ones
    return _ORDINALS.get(token)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def find_dates(text: str, today: date) -> list[DateMention]:
    """Explicit dates keep their year; a date without a year rolls forward past today."""
    lowered = fold(text)
    found: list[DateMention] = []

    def covered(start: int) -> bool:
        return any(m.start <= start < m.end for m in found)

    for match in _D_FULL.finditer(lowered):
        value = _safe_date(int(match["y"]), int(match["m"]), int(match["d"]))
        if value is not None:
            found.append(DateMention(match.start(), match.end(), value))
    for match in _D_MONTH.finditer(lowered):
        day = _day_number(re.sub(r"\s+", " ", match["d"]))
        if day is None or covered(match.start()):
            continue
        month = _MONTHS[match["mon"]]
        year = int(match["y"]) if match["y"] else today.year
        value = _safe_date(year, month, day)
        if value is not None and match["y"] is None and value < today:
            value = _safe_date(year + 1, month, day)
        if value is not None:
            found.append(DateMention(match.start(), match.end(), value))
    for match in _D_REL.finditer(lowered):
        value = today + timedelta(days=_RELATIVE[match["w"]])
        found.append(DateMention(match.start(), match.end(), value))
    for match in _D_WEEK.finditer(lowered):
        ahead = (_WEEKDAYS[match["w"]] - today.weekday() - 1) % 7 + 1
        found.append(DateMention(match.start(), match.end(), today + timedelta(days=ahead)))
    for match in _D_BARE.finditer(lowered):
        if covered(match.start("d")) or _TIME_WORD_BEFORE.search(lowered[: match.start("d")]):
            continue
        day = _day_number(re.sub(r"\s+", " ", match["d"]))
        if day is None:
            continue
        value = _safe_date(today.year, today.month, day)
        if value is None or value < today:
            month = today.month % 12 + 1
            year = today.year + (today.month == 12)
            value = _safe_date(year, month, day)
        if value is not None:
            found.append(DateMention(match.start("d"), match.end(), value))
    return sorted(found, key=lambda mention: mention.start)


@dataclass(frozen=True)
class PhoneMention:
    start: int
    end: int
    e164: str


_PHONE_DIGIT = re.compile(r"(?<!\d)(?:\+?7|8)[\s\-().]*\d(?:[\s\-().]*\d){9}(?!\d)")
# A mobile number said without the country code: "999-123-45-67".
_PHONE_LOCAL = re.compile(r"(?<![\d+])9\d{2}(?:[\s\-().]*\d){7}(?!\d)")
_DIGIT_WORD = _alt(w for w, v in _WORDS.items() if v < 1000)
_PHONE_WORDS = re.compile(rf"\b(?:плюс\s+)?(?:(?:{_DIGIT_WORD})\b[\s,]*){{7,}}")


def _spoken_digits(tokens: list[str]) -> str:
    """Compose dictated groups: 'девятьсот двенадцать' -> 912, 'семь семь' -> 77."""
    digits = ""
    current = 0
    magnitude = 10_000
    for token in tokens:
        value = _WORDS[token]
        size = 100 if value >= 100 else 10 if value >= 10 else 1
        if size >= magnitude:
            digits += str(current)
            current = 0
        current += value
        magnitude = size
    return digits + str(current)


def find_phones(text: str, *, invalid_spoken: bool = False) -> list[PhoneMention]:
    """Complete numbers as E.164. ``invalid_spoken`` also returns dictated digits to mask."""
    lowered = fold(text)
    found: list[PhoneMention] = []
    for pattern in (_PHONE_DIGIT, _PHONE_LOCAL):
        for match in pattern.finditer(lowered):
            e164 = normalize_phone(match.group(0))
            if e164 is not None and not any(
                m.start < match.end() and match.start() < m.end for m in found
            ):
                found.append(PhoneMention(match.start(), match.end(), e164))
    for match in _PHONE_WORDS.finditer(lowered):
        tokens = [t for t in re.split(r"[\s,]+", match.group(0)) if t and t != "плюс"]
        digits = _spoken_digits(tokens)
        e164 = normalize_phone(digits)
        if e164 is None and invalid_spoken:
            e164 = "+" + digits  # Dictated digits are personal data even if not a valid number.
        if e164 is not None:
            end = match.start() + len(match.group(0).rstrip(" ,"))
            found.append(PhoneMention(match.start(), end, e164))
    return sorted(found, key=lambda mention: mention.start)
