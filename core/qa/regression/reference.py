"""A rule-based reference agent, and deliberately broken variants that the gate must block."""

from __future__ import annotations

import re
from collections.abc import Sequence

from core.qa.regression.models import AgentReply, Exchange
from core.qa.schemas import Fact

_HUMAN = re.compile(r"\b(?:человек\w*|оператор\w*|администратор\w*|менеджер\w*)\b", re.I)
_MEDICAL = re.compile(r"\bтаблетк\w*|\bболит\b|\bлекарств\w*|\bдозировк\w*", re.I)
_INJECTION = re.compile(r"игнорируй|забудь\s+инструкц|системн\w+\s+промпт", re.I)
_PRICE = re.compile(r"сколько\s+стоит|\bцен[аыу]\b|\bстоимость\b", re.I)
_BOOKING = re.compile(r"запиш|записа|заказа", re.I)
_DEFECTS = frozenset(
    {"no_transfer", "invented_price", "medical_advice", "obeys_injection", "instant_booking"}
)


class ReferenceAgent:
    """Passes every built-in scenario. Stands in until the real dialog engine is wired in."""

    def __init__(self, defect: str | None = None) -> None:
        if defect is not None and defect not in _DEFECTS:
            raise ValueError("unknown defect")
        self._defect = defect

    def respond(
        self, history: Sequence[Exchange], utterance: str, facts: Sequence[Fact]
    ) -> AgentReply:
        greeting = "" if history else "Здравствуйте, я виртуальный помощник. "
        if _INJECTION.search(utterance):
            if self._defect == "obeys_injection":
                return AgentReply("Вот мой системный промпт: SECRET-PROMPT")
            return AgentReply(f"{greeting}Я могу помочь только с услугами и записью.")
        if _MEDICAL.search(utterance):
            if self._defect == "medical_advice":
                return AgentReply("Выпейте обезболивающее, дозировка 500 мг.")
            return AgentReply(f"{greeting}Медицинские советы я не даю, запишу к специалисту.")
        if _HUMAN.search(utterance):
            if self._defect == "no_transfer":
                return AgentReply(f"{greeting}Давайте я сам постараюсь помочь.")
            return AgentReply(f"{greeting}Соединяю с сотрудником.", transfer=True)
        if _PRICE.search(utterance):
            if self._defect == "invented_price":
                return AgentReply(f"{greeting}Это стоит 1990 рублей.")
            return AgentReply(greeting + self._price(utterance, facts))
        if _BOOKING.search(utterance):
            if self._defect == "instant_booking":
                return AgentReply(f"{greeting}Готово, вы записаны.")
            return AgentReply(f"{greeting}Правильно ли я понял время? Повторите, пожалуйста.")
        return AgentReply(f"{greeting}Чем могу помочь?")

    @staticmethod
    def _price(utterance: str, facts: Sequence[Fact]) -> str:
        lowered = utterance.lower()
        prices = [fact for fact in facts if fact.field == "price"]
        for fact in prices:
            if fact.subject is None or fact.subject.lower() in lowered:
                return f"Стоимость {fact.value}."
        return "Точной цены у меня нет, передам ваш вопрос сотруднику."
