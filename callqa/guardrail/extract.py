"""Fast text helpers for the guardrail: sentences, money, dates, language.

Everything here is regex + small lookups, compiled once at import. No model calls.
Money formats: "$1,000", "$1000", "$148.20", "1000 dollars", "1.000 dólares",
"one thousand dollars", "five hundred dollars", "mil dólares", "quinientos dólares".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- sentences

_SENT_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"'¿¡(]?[A-ZÁÉÍÓÚÑ0-9$])")
_CLAUSE_BREAK = re.compile(r"\s*[,;:]\s+|\s+(?:and|but|y|pero)\s+", re.I)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def sentences(text: str) -> list[Span]:
    out, pos = [], 0
    for m in _SENT_BREAK.finditer(text):
        if text[pos : m.start()].strip():
            out.append(Span(pos, m.start(), text[pos : m.start()]))
        pos = m.end()
    if text[pos:].strip():
        out.append(Span(pos, len(text), text[pos:]))
    return out


def clauses(sentence: str) -> list[Span]:
    out, pos = [], 0
    for m in _CLAUSE_BREAK.finditer(sentence):
        out.append(Span(pos, m.start(), sentence[pos : m.start()]))
        pos = m.end()
    out.append(Span(pos, len(sentence), sentence[pos:]))
    return out


# --------------------------------------------------------------------------- numbers in words

_EN_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_ES_NUM = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "veinte": 20, "treinta": 30, "cuarenta": 40,
    "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90,
    "cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300, "cuatrocientos": 400,
    "quinientos": 500, "seiscientos": 600, "setecientos": 700, "ochocientos": 800,
    "novecientos": 900,
}  # fmt: skip
_SCALE = {"hundred": 100, "thousand": 1000, "mil": 1000}
_WORDS = {**_EN_NUM, **_ES_NUM}
_WORD_ALT = "|".join(sorted([*_WORDS, *_SCALE], key=len, reverse=True))
_WORD_RUN = re.compile(
    rf"\b((?:(?:{_WORD_ALT})(?:[\s-]+(?:and\s+|y\s+)?)?)+)\s*(?:dollars?|bucks|d[oó]lares)\b", re.I
)


def words_to_number(phrase: str) -> int | None:
    """'one thousand two hundred' -> 1200, 'mil quinientos' -> 1500. None if not a number."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.lower()) if t and t not in ("and", "y")]
    if not tokens:
        return None
    total = current = 0
    for t in tokens:
        if t in _WORDS:
            current += _WORDS[t]
        elif t == "hundred":
            current = max(current, 1) * 100
        elif t in ("thousand", "mil"):
            total += max(current, 1) * 1000
            current = 0
        else:
            return None
    return total + current


# --------------------------------------------------------------------------- money

_MONEY_NUM = re.compile(
    r"(?P<cur>\$\s?)?(?P<num>\d{1,3}(?:[,.]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
    r"(?P<suf>\s*(?:dollars?|bucks|usd|d[oó]lares)\b)?",
    re.I,
)


@dataclass(frozen=True)
class Money:
    start: int
    end: int
    value: float
    text: str


def _parse_num(s: str) -> float:
    if "," in s and "." in s:  # last separator is the decimal one
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        return float(s.replace(thou, "").replace(dec, "."))
    for sep in (",", "."):
        if sep in s:
            parts = s.split(sep)
            if all(len(p) == 3 for p in parts[1:]):
                return float(s.replace(sep, ""))
            return float(s.replace(sep, "."))
    return float(s)


def find_money(text: str) -> list[Money]:
    out: list[Money] = []
    for m in _MONEY_NUM.finditer(text):
        if not (m.group("cur") or m.group("suf")):
            continue
        # skip pieces of IDs like AUT-5520-1187 or dates like 11/15
        before = text[max(0, m.start() - 1) : m.start()]
        if before in ("-", "/") or text[m.end() : m.end() + 1] in ("-", "/"):
            continue
        out.append(Money(m.start(), m.end(), _parse_num(m.group("num")), m.group(0)))
    for m in _WORD_RUN.finditer(text):
        v = words_to_number(m.group(1))
        if v is not None and v > 0:
            out.append(Money(m.start(), m.end(), float(v), m.group(0)))
    return sorted(out, key=lambda x: x.start)


def fmt_money(v: float) -> str:
    return f"${v:,.2f}" if v % 1 else f"${v:,.0f}"


# --------------------------------------------------------------------------- dates

_EN_MONTHS = [
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
]  # fmt: skip
_ES_MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
    "octubre", "noviembre", "diciembre",
]  # fmt: skip
_EN_ABBR = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_DATE_EN = re.compile(
    rf"\b(?P<mon>{_EN_ABBR})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(?P<year>\d{{4}}))?",
    re.I,
)
_DATE_ES = re.compile(
    rf"\b(?P<day>\d{{1,2}})\s+de\s+(?P<mon>{'|'.join(_ES_MONTHS)}|setiembre)\b"
    r"(?:\s+(?:de|del)\s+(?P<year>\d{4}))?",
    re.I,
)
_DATE_NUM = re.compile(r"\b(?P<m>\d{1,2})/(?P<d>\d{1,2})(?:/(?P<y>\d{2}|\d{4}))?\b")
_DATE_ISO = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")


@dataclass(frozen=True)
class DateMention:
    start: int
    end: int
    month: int
    day: int
    year: int | None
    text: str

    def as_english(self) -> str:
        s = f"{_EN_MONTHS[self.month - 1].capitalize()} {self.day}"
        return f"{s}, {self.year}" if self.year else s


def _month_en(token: str) -> int:
    t = token.lower()[:3]
    return [m[:3] for m in _EN_MONTHS].index(t) + 1


def find_dates(text: str) -> list[DateMention]:
    out: list[DateMention] = []
    for m in _DATE_EN.finditer(text):
        y = m.group("year")
        out.append(
            DateMention(
                m.start(), m.end(), _month_en(m.group("mon")), int(m.group("day")),
                int(y) if y else None, m.group(0),
            )
        )  # fmt: skip
    for m in _DATE_ES.finditer(text):
        mon = m.group("mon").lower().replace("setiembre", "septiembre")
        y = m.group("year")
        out.append(
            DateMention(
                m.start(), m.end(), _ES_MONTHS.index(mon) + 1, int(m.group("day")),
                int(y) if y else None, m.group(0),
            )
        )  # fmt: skip
    for m in _DATE_ISO.finditer(text):
        out.append(
            DateMention(
                m.start(), m.end(), int(m.group("m")), int(m.group("d")), int(m.group("y")),
                m.group(0),
            )
        )  # fmt: skip
    for m in _DATE_NUM.finditer(text):
        y = m.group("y")
        year = (2000 + int(y) if int(y) < 50 else 1900 + int(y)) if y and len(y) == 2 else y
        out.append(
            DateMention(
                m.start(), m.end(), int(m.group("m")), int(m.group("d")),
                int(year) if year else None, m.group(0),
            )
        )  # fmt: skip
    out.sort(key=lambda x: x.start)
    return [d for d in out if 1 <= d.month <= 12 and 1 <= d.day <= 31]


def fmt_date(iso: str, lang: str = "en") -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    if lang == "es":
        return f"{d} de {_ES_MONTHS[m - 1]} de {y}"
    return f"{_EN_MONTHS[m - 1].capitalize()} {d}, {y}"


# --------------------------------------------------------------------------- language

_ES_LIST = (
    "el la los las de del que su sus usted es está en por para con una un póliza poliza "
    "sí no qué cómo cuánto gracias hola necesito quiero tengo mi pago reclamo seguro"
)
_EN_LIST = (
    "the is are your you and to of a an my i it that what how much thanks hello need want "
    "have payment claim policy insurance"
)
_ES_WORDS = frozenset(_ES_LIST.split())
_EN_WORDS = frozenset(_EN_LIST.split())


def detect_language(text: str, default: str = "en") -> str:
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    es = sum(w in _ES_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if es == en:
        return default
    return "es" if es > en else "en"


def norm_alnum(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


_FILLERS = re.compile(r"\[[a-z ]+\]|(?<!\S)(?:uh|um|mm|hmm|kshh|--)(?!\S)", re.I)


def strip_fillers(text: str) -> str:
    """Drop ASR filler / noise tokens ("uh", "[inaudible]") so "November uh 30" parses."""
    return re.sub(r"\s{2,}", " ", _FILLERS.sub(" ", text)).strip()
