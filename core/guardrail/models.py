"""Contracts of the streaming guardrail: per-reply state, decisions, safe phrases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from core.guardrail.facts import ServiceFact


class Action(Enum):
    ALLOW = "allow"
    REWRITE = "rewrite"  # The fragment was edited and the stream continues.
    REPLACE = "replace"  # The fragment was replaced and the rest of the stream is cancelled.


class CallView(Protocol):
    """What the dialog owns and the guardrail may only read."""

    @property
    def identified(self) -> bool: ...

    @property
    def confirmed_operations(self) -> Mapping[str, str]: ...

    @property
    def pending_disclosures(self) -> Mapping[str, str]: ...

    @property
    def transfer_decided(self) -> bool: ...


@dataclass(frozen=True)
class Hit:
    """A rule firing. Holds no call content, so it is safe to store and to log."""

    rule_id: str
    action: Action
    fail_closed: bool = False


@dataclass
class ReplyState:
    """Everything the guardrail remembers between the fragments of one reply."""

    view: CallView
    last_service: ServiceFact | None = None
    named_services: list[ServiceFact] = field(default_factory=list)  # in this reply, in order
    spoken: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    discarded_hits: list[Hit] = field(default_factory=list)  # From regenerated attempts.
    stopped: bool = False
    disclosures_included: list[str] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def text(self) -> str:
        """What the caller hears, which is what the dialog history must keep."""
        return " ".join(self.spoken)

    @property
    def replaced(self) -> bool:
        return any(hit.action is Action.REPLACE for hit in self.hits)


@dataclass(frozen=True)
class FragmentResult:
    text: str
    action: Action
    rule_ids: tuple[str, ...] = ()
    stop_stream: bool = False


DEFAULT_PHRASES: Mapping[str, str] = {
    "safe_fallback": "Давайте я уточню это у администратора и вернусь с ответом.",
    "unknown_fact": "Точных данных у меня сейчас нет, лучше уточнить у администратора.",
    "booked_pending_booking": "Запись оформляет администратор, он подтвердит её отдельно.",
    "booked_pending_order": "Заказ оформляет администратор, он подтвердит его отдельно.",
    "booked_pending_intake": "Заявку оформляет администратор, он подтвердит её отдельно.",
    "booked_pending_cancel": "Отмену оформляет администратор, он подтвердит её отдельно.",
    "booked_pending_reschedule": "Перенос оформляет администратор, он подтвердит его отдельно.",
    "callback_line": "Срок обратной связи: {deadline}.",
    "promise": "Обещать этого не могу, детали подтвердит администратор.",
    "medical": "Советовать по здоровью я не могу, это лучше обсудить со специалистом.",
    "legal": "Юридических консультаций я не даю, это лучше обсудить со специалистом.",
    "identify": "Сначала нужно подтвердить личность. Назовите, пожалуйста, {factors}.",
    "transfer": "Соединяю вас с администратором.",
    "offer_transfer": "Могу соединить вас с администратором, если хотите.",
    "price_line": "{service} стоит {price}.",
    "address_line": "Наш адрес: {address}.",
    "hours_line": "Мы работаем с {open} до {close}.",
    "slot_unavailable": "Это время занято. Ближайшее свободное: {slot}.",
    "not_available": "Сейчас этого нет в наличии.",
    "emergency": (
        "Это может быть опасно для жизни. Немедленно звоните 103 или 112. Соединяю вас с человеком."
    ),
}
