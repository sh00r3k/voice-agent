"""Carries out a decision to hand the call to a person, and every way that can end."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from apps.voice.tools import DatabaseUnavailable
from core.providers.base import ProviderError, Telephony, TransferStatus
from core.transfer import ForwardingMode, Route, TransferReason, transfer_route


@dataclass(frozen=True)
class TransferAudio:
    apology: bytes = b"apology"
    busy: bytes = b"busy"
    after_hours: bytes = b"after-hours"


@dataclass
class CallTransfer:
    call_id: str
    telephony: Telephony
    transfer_target: str
    mode: ForwardingMode
    working_hours: Callable[[], bool]
    create_request: Callable[[str], Awaitable[None]]
    alert: Callable[[str], Awaitable[None]]
    caller_lines: Callable[[], list[str]] = lambda: []
    whisper_supported: bool = False
    returning_call: bool = False
    summary_channel: Callable[[str], Awaitable[None]] | None = None
    audio: TransferAudio = field(default_factory=TransferAudio)
    reason: TransferReason | None = None
    transferred: bool = False
    ended: bool = False
    transferred_at: datetime | None = None
    summary: str | None = None

    async def __call__(self, reason: TransferReason) -> None:
        if self.reason is not None:
            return  # The first decision wins; a call is handed over once.
        self.reason = reason

        if self.returning_call:
            await self.alert("transfer.loop_detected")
            await self._callback(self.audio.apology)
            return
        if transfer_route(self.mode, working_hours=self.working_hours()) is not (
            Route.TRANSFER_TARGET
        ):
            await self._callback(self.audio.after_hours)
            return

        summary = f"Причина: {reason.value}. Абонент: {' '.join(self.caller_lines()[-3:])}"[:300]
        self.summary = summary
        whisper = summary if self.whisper_supported else None
        try:
            status = await self.telephony.transfer(self.call_id, self.transfer_target, whisper)
        except ProviderError:
            status = TransferStatus.FAILED
        if status is not TransferStatus.COMPLETED:
            self.summary = None  # No one took the call, so no operator reads this.
            await self._callback(self.audio.busy)
            return
        try:
            if whisper is None:
                await self.telephony.send_sms(self.transfer_target, summary)
        except ProviderError:
            await self.alert("alert.transfer_summary_not_sent")
        if self.summary_channel is not None:
            await self.summary_channel(summary)
        self.transferred = True
        self.transferred_at = datetime.now(UTC)
        self.ended = True

    async def _callback(self, audio: bytes) -> None:
        assert self.reason is not None
        try:
            await self.create_request(self.reason.value)
        except DatabaseUnavailable:
            # Nothing is promised: the caller hears the message and an alert reaches a person.
            await self.alert("alert.request_not_saved")
        try:
            await self.telephony.play(self.call_id, audio, "")
        except ProviderError:
            await self.alert("alert.message_not_played")
        self.ended = True
