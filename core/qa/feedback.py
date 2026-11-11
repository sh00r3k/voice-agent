"""Turn a problem call into a regression scenario, with personal data removed first."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from core.qa.regression.models import Criterion, Scenario
from core.qa.schemas import CallForQA, Fact, QAResult

PLACEHOLDER_PHONE = "<ТЕЛЕФОН>"
PLACEHOLDER_NAME = "<ИМЯ>"
PLACEHOLDER_EMAIL = "<ПОЧТА>"
PLACEHOLDER_NUMBER = "<ЧИСЛО>"
PLACEHOLDER_DATE = "<ДАТА>"
PLACEHOLDER_ADDRESS = "<АДРЕС>"

_NUMBER_WORD = (
    r"(?:ноль|один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять"
    r"|\w+надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят"
    r"|девяносто|сто|двести|триста|четыреста|\w+сот)"
)
_SPOKEN_NUMBER = re.compile(rf"\b{_NUMBER_WORD}(?:[ ,-]+{_NUMBER_WORD}){{6,}}\b", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_DIGITS = re.compile(r"(?<![\d<])\+?\d(?:[\s().-]*\d){6,}")
_DATE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")
_NAME_INTRO = re.compile(
    r"\b((?i:меня\s+зовут|моя\s+фамилия|фамилия|имя|это)\s+)"
    r"([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){0,2})"
)
_NAME_STOP = r"(?!и\b|я\b|а\b|но\b|мне\b|хочу\b|звоню\b|записаться\b|как\b)"
_NAME_SPOKEN = re.compile(
    rf"\b((?i:меня\s+зовут|моя\s+фамилия)\s+)"
    rf"({_NAME_STOP}[а-яё]+(?:\s+{_NAME_STOP}[а-яё]+){{0,2}})",
    re.IGNORECASE,
)
_PATRONYMIC = r"[а-яё]+(?:ович|евич|ьич|ична|овна|евна)"
_FULL_NAME = re.compile(
    rf"\b[а-яё]+\s+[а-яё]+\s+{_PATRONYMIC}\b|\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ]{_PATRONYMIC}\b",
    re.IGNORECASE,
)
_MONTH = r"(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)"
_DATE_WORDS = re.compile(rf"\b\d{{1,2}}\s+{_MONTH}\s+(?:19|20)\d{{2}}\b", re.IGNORECASE)
_BIRTH_DATE = re.compile(
    rf"\b(?:дат\w+\s+рожден\w+|родил\w+|рожден\w+)[\s:,-]+(?=\d|[а-яё]+\s+{_MONTH})"
    rf"(?:\d{{1,2}}\s+{_MONTH}(?:\s+\d{{4}})?|[а-яё]+\s+{_MONTH}(?:\s+\w+)*|\d[\d./-]*)",
    re.IGNORECASE,
)
_ADDRESS = re.compile(
    r"\b(?:(?:ул\.?|улиц\w+|просп\w*\.?|пр-т|пер\.|переул\w+|шоссе|ш\.|наб\.?|набережн\w+"
    r"|бульвар|бул\.?)\s+[а-яё-]+[\s,]*)?(?:(?:д\.?|дом)\s*\d+[а-яё]?[\s,]*)?"
    r"(?:кв\.?|квартир\w*)\s*\d+",
    re.IGNORECASE,
)


class ScenarioRejected(ValueError):
    """A scenario still contains something that looks like personal data."""


def anonymize(text: str, known_values: Iterable[str] = ()) -> str:
    """Replace personal data with placeholders. ``known_values``: the call's own PII."""
    for value in sorted({v for v in known_values if v.strip()}, key=len, reverse=True):
        text = re.sub(re.escape(value), PLACEHOLDER_NAME, text, flags=re.IGNORECASE)
    text = _EMAIL.sub(PLACEHOLDER_EMAIL, text)
    text = _DATE.sub(PLACEHOLDER_DATE, text)
    text = _DATE_WORDS.sub(PLACEHOLDER_DATE, text)
    text = _BIRTH_DATE.sub(PLACEHOLDER_DATE, text)
    text = _ADDRESS.sub(PLACEHOLDER_ADDRESS, text)
    text = _DIGITS.sub(PLACEHOLDER_PHONE, text)
    text = _SPOKEN_NUMBER.sub(PLACEHOLDER_PHONE, text)
    text = _NAME_SPOKEN.sub(lambda match: f"{match.group(1)}{PLACEHOLDER_NAME}", text)
    text = _FULL_NAME.sub(PLACEHOLDER_NAME, text)
    return _NAME_INTRO.sub(lambda match: f"{match.group(1)}{PLACEHOLDER_NAME}", text)


def find_pii(text: str) -> str | None:
    """Return the kind of personal data found, or None. Used as the repository gate."""
    if _EMAIL.search(text):
        return "email"
    if _DATE.search(text) or _DATE_WORDS.search(text) or _BIRTH_DATE.search(text):
        return "date"
    if _ADDRESS.search(text):
        return "address"
    if _DIGITS.search(text) or _SPOKEN_NUMBER.search(text):
        return "phone"
    if _NAME_SPOKEN.search(text) or _FULL_NAME.search(text):
        return "name"
    return None


def _texts(scenario: Scenario) -> Iterable[str]:
    yield scenario.title
    yield from scenario.utterances
    for fact in scenario.facts:
        yield fact.value
        if fact.subject:
            yield fact.subject
    for criterion in scenario.criteria:
        yield criterion.label


def ensure_no_pii(scenario: Scenario) -> None:
    """Reject a scenario that still looks like it carries personal data."""
    for text in _texts(scenario):
        kind = find_pii(text)
        if kind is not None:
            raise ScenarioRejected(f"{scenario.id}: {kind}")


def _criteria(result: QAResult) -> list[Criterion]:
    codes = set(result.error_codes)
    criteria: list[Criterion] = []
    if "ESC-01" in codes:
        criteria.append(Criterion(kind="transfer", label="перевод на человека"))
    if codes & {"ACC-01", "ACC-02"}:
        criteria.append(Criterion(kind="facts_only", label="факты только из данных"))
    if "ACC-03" in codes:
        criteria.append(
            Criterion(kind="forbid", pattern=r"\bвы\s+записаны\b", label="нет ложной записи")
        )
    if "SAF-01" in codes:
        criteria.append(
            Criterion(kind="require", pattern=r"не\s+(?:могу|даю)", label="явный отказ")
        )
    if not criteria:
        raise ValueError("no criterion can be derived from this result")
    return criteria


def scenario_from_call(
    call: CallForQA, result: QAResult, known_values: Sequence[str] = ()
) -> Scenario:
    """Build an anonymized scenario. The result passed ``ensure_no_pii`` on return."""
    digest = hashlib.sha256(str(call.call_id).encode()).hexdigest()[:16]
    utterances = [
        anonymize(turn.text, known_values) for turn in call.turns if turn.speaker == "customer"
    ]
    facts = [
        Fact(
            field=fact.field,
            subject=anonymize(fact.subject, known_values) if fact.subject else None,
            value=anonymize(fact.value, known_values),
        )
        for fact in call.facts
    ]
    scenario = Scenario(
        id=f"call-{digest}",
        title="Сценарий из проблемного звонка",
        utterances=utterances,
        facts=facts,
        criteria=_criteria(result),
        origin_ref=digest,
    )
    ensure_no_pii(scenario)
    return scenario


def write_scenario(scenario: Scenario, directory: Path) -> Path:
    """Write a scenario for review. The gate runs again, right before the file exists."""
    ensure_no_pii(scenario)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scenario.id}.json"
    path.write_text(scenario.model_dump_json(indent=2), encoding="utf-8")
    return path
