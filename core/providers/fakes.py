"""Deterministic providers with configured latency and failures, for tests and load runs."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from core.providers.base import (
    ChatMessage,
    DialOutcome,
    DialResult,
    ProviderError,
    ToolCall,
    Transcript,
    TransferStatus,
)
from core.providers.media import MediaEvent, MediaEventKind


@dataclass
class FakeLLM:
    tokens: Sequence[str | ToolCall] = ("Здравствуйте.",)
    first_token_delay: float = 0.0
    token_delay: float = 0.0
    fail_after_tokens: int | None = None
    calls: int = 0
    cancelled: int = 0

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str | ToolCall]:
        self.calls += 1
        try:
            await asyncio.sleep(self.first_token_delay)
            for index, token in enumerate(self.tokens):
                if self.fail_after_tokens is not None and index >= self.fail_after_tokens:
                    raise ProviderError("llm.failed")
                if index:
                    await asyncio.sleep(self.token_delay)
                yield token
            if self.fail_after_tokens is not None and self.fail_after_tokens >= len(self.tokens):
                raise ProviderError("llm.failed")
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


@dataclass
class FakeTTS:
    delay: float = 0.0
    chunks: int = 2
    failing: bool = False
    fail_after_chunks: int | None = None
    chunk_bytes: int = 0
    spoken: list[str] = field(default_factory=list)
    cancelled: int = 0

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if self.failing:
            raise ProviderError("tts.failed")
        self.spoken.append(text)
        try:
            await asyncio.sleep(self.delay)
            for index in range(self.chunks):
                if self.fail_after_chunks is not None and index >= self.fail_after_chunks:
                    raise ProviderError("tts.failed")
                yield f"{text}#{index}".encode().ljust(self.chunk_bytes, b"\x00")
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


@dataclass
class FakeSTT:
    """Replays one scripted list of results per connection; an exception ends that connection."""

    connections: list[list[Transcript | Exception]] = field(default_factory=list)
    opened: int = 0
    received: list[bytes] = field(default_factory=list)

    async def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        index = self.opened
        self.opened += 1
        if index >= len(self.connections):
            raise ProviderError("stt.unavailable")
        async for chunk in audio:
            self.received.append(chunk)
            break
        for item in self.connections[index]:
            if isinstance(item, Exception):
                raise item
            yield item
        async for chunk in audio:  # A live connection stays open until the audio ends.
            self.received.append(chunk)


@dataclass
class FakeMediaProtocol:
    """JSON events with base64 PCM; stands in for a provider's media stream."""

    sample_rate: int = 8000

    def decode(self, data: str | bytes) -> MediaEvent | None:
        event = json.loads(data)
        if event["event"] == "media":
            return MediaEvent(MediaEventKind.AUDIO, base64.b64decode(event["audio"]))
        if event["event"] == "stop":
            return MediaEvent(MediaEventKind.STOP)
        return None

    def encode_audio(self, pcm: bytes) -> str:
        return json.dumps({"event": "media", "audio": base64.b64encode(pcm).decode()})

    def encode_clear(self) -> str:
        return json.dumps({"event": "clear"})


@dataclass
class FakeTelephony:
    transfer_result: TransferStatus = TransferStatus.COMPLETED
    played: list[tuple[str, bytes, str]] = field(default_factory=list)
    cleared: int = 0
    transfers: list[tuple[str, str, str | None]] = field(default_factory=list)
    sms: list[tuple[str, str]] = field(default_factory=list)
    hangups: list[str] = field(default_factory=list)

    async def play(self, call_id: str, audio: bytes, mark: str) -> None:
        self.played.append((call_id, audio, mark))

    async def clear_audio(self, call_id: str) -> None:
        self.cleared += 1

    async def transfer(
        self, call_id: str, target: str, whisper: str | None = None
    ) -> TransferStatus:
        self.transfers.append((call_id, target, whisper))
        return self.transfer_result

    async def send_sms(self, target: str, text: str) -> None:
        self.sms.append((target, text))

    async def hangup(self, call_id: str) -> None:
        self.hangups.append(call_id)

    async def dial(
        self, target: str, caller_id: str, idempotency_key: str, *, call_token: str
    ) -> DialResult:
        return DialResult(f"fake-{idempotency_key}", DialOutcome.ANSWERED)

    async def lookup(self, idempotency_key: str) -> DialResult | None:
        return None
