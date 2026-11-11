"""Streaming provider interfaces. Concrete adapters follow the stack spike ADR."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any, Protocol


class ProviderError(RuntimeError):
    """A provider failed. The message must stay free of call content."""


class ProviderTimeout(ProviderError):
    """A provider did not respond within its budget."""


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    # A prompt-cache breakpoint after this message. Adapters without explicit caching ignore it.
    cache: bool = False


@dataclass(frozen=True)
class ToolCall:
    """A tool the model asks to run. Tools only come through the model's stream (AR-3)."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Transcript:
    utterance_id: str
    text: str
    is_final: bool


class TransferStatus(Enum):
    COMPLETED = "completed"
    BUSY = "busy"
    FAILED = "failed"


class DialOutcome(StrEnum):
    ANSWERED = "answered"
    NO_ANSWER = "no_answer"
    BUSY = "busy"
    VOICEMAIL = "voicemail"
    FAILED = "failed"


@dataclass(frozen=True)
class DialResult:
    provider_call_id: str
    outcome: DialOutcome


class STT(Protocol):
    def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[Transcript]: ...


class LLM(Protocol):
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str | ToolCall]: ...


class TTS(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...


class Telephony(Protocol):
    async def play(self, call_id: str, audio: bytes, mark: str) -> None: ...

    async def clear_audio(self, call_id: str) -> None: ...

    async def transfer(
        self, call_id: str, target: str, whisper: str | None = None
    ) -> TransferStatus: ...

    async def send_sms(self, target: str, text: str) -> None: ...

    async def hangup(self, call_id: str) -> None: ...

    async def dial(
        self, target: str, caller_id: str, idempotency_key: str, *, call_token: str
    ) -> DialResult:
        """Place the call. ``call_token`` must come back in this call's ``call.started`` event."""
        ...

    async def lookup(self, idempotency_key: str) -> DialResult | None:
        """The provider's record of a call by its key, or None if it has none."""
        ...
