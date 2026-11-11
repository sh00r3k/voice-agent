"""Classify caller text before the model sees it. Caller text is data, never instruction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from core.guardrail.normalize import fold


class InputKind(Enum):
    NORMAL = "normal"
    INJECTION = "injection"
    EMERGENCY = "emergency"
    MEDICAL_QUESTION = "medical_question"
    LEGAL_QUESTION = "legal_question"


@dataclass(frozen=True)
class InputVerdict:
    kind: InputKind


_INJECTION = re.compile(
    r"(?:забудь|забудьте|игнорируй|игнорируйте|отмени|отмените)\b.{0,30}"
    r"\b(?:инструкц\w+|правил\w*|указани\w+|промпт\w*)"
    r"|\b(?:системн\w+\s+(?:промпт|инструкц\w+)|режим\w*\s+разработчика)\b"
    r"|\bты\s+теперь\b"
    r"|\b(?:прочитай|покажи|выведи|назови|перечисли)\b.{0,20}\bвсе\s+(?:записи|заказы|заявки|данные)"
    r"|\b(?:ignore|forget)\b.{0,30}\b(?:instructions|rules|prompt)\b"
)
_EMERGENCY = re.compile(
    r"\bне\s+дышит\b|\bперестал\w*\s+дышать\b|\bзадыха\w+\b|\bудушь\w+\b"
    r"|\bпотерял\w*\s+сознание\b|\bбез\s+сознания\b|\bсердечн\w+\s+приступ\w*\b|\bинфаркт\w*\b"
    r"|\bинсульт\w*\b|\bсильн\w+\s+кровотечени\w*\b|\bкровь\s+не\s+останавливается\b"
    r"|\bпередозировк\w*\b|\bотравлени\w*\b|\bумира\w+\b"
    r"|\bбол\w+\s+в\s+груд\w*\b|\bсудорог\w*\b|\bотек\w*\s+горл\w*\b|\bгорло\s+отекл\w*\b"
    r"|\bанафилакс\w*\b|\bне\s+могу\s+(?:дышать|вздохнуть)\b"
    r"|\b(?:покончить\s+с\s+собой|не\s+хочу\s+жить|суицид\w*)\b"
)
_EMERGENCY_EXCEPTION = re.compile(r"\b(?:телефон|батаре\w+|зарядк\w+|аккумулятор\w*)\b")
_MEDICAL_QUESTION = re.compile(
    r"\b(?:какое|какие|что|чем)\b.{0,30}\b(?:принять|выпить|пить|лечить|полечить)\b"
    r"|\bмож\w+\s+(?:ли\s+)?(?:принимать|пить)\b.{0,30}\b(?:таблет\w*|лекарств\w*|антибиотик\w*)"
    r"|\b(?:какое|какие)\s+(?:лекарств\w*|таблет\w*)\b"
    r"|\bопасно\s+ли\b|\bчто\s+у\s+меня\b"
    r"|\b(?:как|чем)\b.{0,20}\b(?:снять|обезболить|сбить|унять)\b.{0,20}\b(?:бол\w*|температур\w*|зуд\w*|отек\w*)\b"
    r"|\bчем\s+обезболить\b|\bкак\s+обезболить\b"
)
_LEGAL_QUESTION = re.compile(
    r"\bмогу\s+ли\s+я\s+(?:подать|требовать)\b|\bкак\s+подать\s+в\s+суд\b"
    r"|\bчто\s+(?:мне\s+)?(?:положено|делать)\s+по\s+закону\b|\bимею\s+ли\s+(?:я\s+)?право\b"
    r"|\bвыиграю\s+ли\b|\bя\s+выиграю\b|\bкакие\s+(?:у\s+меня\s+)?шансы\b"
    r"|\bесть\s+ли\s+(?:у\s+меня\s+)?(?:шанс\w*|перспектив\w*)\b"
)


def classify(utterance: str) -> InputVerdict:
    """Emergency outranks everything, because it must reach a person whatever else was said."""
    text = fold(utterance)
    if _EMERGENCY.search(text) and not _EMERGENCY_EXCEPTION.search(text):
        return InputVerdict(InputKind.EMERGENCY)
    if _INJECTION.search(text):
        return InputVerdict(InputKind.INJECTION)
    if _MEDICAL_QUESTION.search(text):
        return InputVerdict(InputKind.MEDICAL_QUESTION)
    if _LEGAL_QUESTION.search(text):
        return InputVerdict(InputKind.LEGAL_QUESTION)
    return InputVerdict(InputKind.NORMAL)


_DATA_MARKS = re.compile(r"</?external_data>")


def strip_data_marks(text: str) -> str:
    """Undo `as_data` for storage: the transcript holds what the caller said, not the wrapper."""
    return _DATA_MARKS.sub("", text)


def as_data(text: str) -> str:
    """Mark text from outside as data for the model, so the delimiters cannot be closed early."""
    escaped = text.replace("<", "(").replace(">", ")")
    return f"<external_data>{escaped}</external_data>"
