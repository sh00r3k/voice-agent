"""What a pack may add to one live call, so the core never has to name a pack (AR-1).

The application layer maps pack ids to factories. Everything here has a safe default, so a pack
overrides only the hooks it needs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from core.dialog.gateway import ToolHandler
from core.guardrail.facts import FactSnapshot, FactSource
from core.integrations.models import BookingAdapter


@dataclass(frozen=True)
class CallerScreen:
    """A caller's words after a pack's screen. ``text`` is what may be stored and processed."""

    text: str
    stopped: bool = False
    phrase: str | None = None


@dataclass(frozen=True)
class WorkRequest:
    """A request for a person, visible in the console. Holds personal data: never log it."""

    kind: Literal["intake", "order"]
    reason: str
    contact_phone: str
    topic: str
    dedupe_key: str
    contact_name: str | None = None
    callback_promised: str | None = None
    urgent: bool = False


FileRequest = Callable[[WorkRequest], Awaitable[str]]


@dataclass(frozen=True)
class CallContext:
    call_id: UUID
    tenant_id: UUID
    location_id: UUID
    settings: Mapping[str, Any]
    snapshot: FactSnapshot
    file_request: FileRequest
    now: Callable[[], datetime]


class CallExtension:
    """The defaults: nothing is screened, added or changed."""

    def __init__(self, context: CallContext) -> None:
        self.context = context

    def screen(self, utterance: str) -> CallerScreen:
        return CallerScreen(utterance)

    def mask(self, partial: str) -> str:
        """Mask an interim transcript. Must not change state a final transcript relies on."""
        return partial

    def note_bot(self, text: str, *, interrupted: bool) -> None: ...

    def note_caller(self, text: str) -> None: ...

    def fact_source(self) -> FactSource | None:
        return None

    def handlers(self) -> Mapping[str, ToolHandler]:
        return {}

    def booking_adapter(self, adapter: BookingAdapter | None) -> BookingAdapter | None:
        return adapter


CallExtensionFactory = Callable[[CallContext], CallExtension]
