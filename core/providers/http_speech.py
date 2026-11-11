"""STT and TTS clients for the model-gpu server (deploy/model-gpu/, ADR-0009).

STT: PCM16 mono 8 kHz goes up a WebSocket, finished phrases come back as JSON. The server cuts
speech with its own VAD. TTS: one fragment of text in, PCM16 mono 8 kHz out.
Errors carry only a code (SR-1).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from core.providers.base import ProviderError, ProviderTimeout, Transcript

TOKEN_HEADER = "X-Model-Token"
# 200 ms of 8 kHz PCM16: small enough for the pipeline's barge-in, large enough to be cheap.
TTS_CHUNK_BYTES = 3200
_END = object()


class ModelServerSTT:
    def __init__(self, ws_url: str, token: str, *, connect_timeout: float = 5.0) -> None:
        self._url = ws_url
        self._token = token
        self._connect_timeout = connect_timeout

    async def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        # Ids are unique per connection: the supervisor drops ids it has already seen, and a
        # reconnect restarts the server's count.
        connection = uuid.uuid4().hex[:12]
        try:
            async with connect(
                self._url,
                additional_headers={TOKEN_HEADER: self._token},
                open_timeout=self._connect_timeout,
                max_size=2**20,
            ) as socket:
                pump = asyncio.create_task(_pump(socket, audio))
                try:
                    async for message in socket:
                        event = _event(message)
                        if event is None:
                            continue
                        text = str(event.get("text", "")).strip()
                        if text:
                            yield Transcript(
                                f"{connection}:{event.get('id', '')}",
                                text,
                                event.get("type") == "final",
                            )
                    if pump.done() and pump.exception() is not None:
                        raise ProviderError("stt.send_failed")
                finally:
                    pump.cancel()
                    with contextlib.suppress(asyncio.CancelledError, WebSocketException):
                        await pump
        except TimeoutError:
            raise ProviderTimeout("stt.connect_timeout") from None
        except (OSError, WebSocketException):
            raise ProviderError("stt.transport") from None


async def _pump(socket: ClientConnection, audio: AsyncIterator[bytes]) -> None:
    async for chunk in audio:
        await socket.send(chunk)
    # The caller hung up: the server flushes the last phrase and closes.
    await socket.send(json.dumps({"type": "end"}))


def _event(message: str | bytes) -> dict[str, object] | None:
    if isinstance(message, bytes):
        return None
    try:
        event = json.loads(message)
    except json.JSONDecodeError:
        raise ProviderError("stt.bad_event") from None
    if not isinstance(event, dict):
        raise ProviderError("stt.bad_event")
    if event.get("type") == "error":
        raise ProviderError("stt.server_error")
    return event if event.get("type") in ("final", "interim") else None


class ModelServerTTS:
    def __init__(
        self,
        url: str,
        token: str,
        *,
        speaker: str = "xenia",
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = url.rstrip("/") + "/tts"
        self._token = token
        self._speaker = speaker
        self._timeout = timeout
        self._transport = transport

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.post(
                    self._url,
                    json={"text": text, "speaker": self._speaker},
                    headers={TOKEN_HEADER: self._token},
                )
        except httpx.TimeoutException:
            raise ProviderTimeout("tts.timeout") from None
        except httpx.HTTPError:
            raise ProviderError("tts.transport") from None
        if response.status_code != 200:
            raise ProviderError(f"tts.http_{response.status_code}")
        pcm = response.content
        if len(pcm) % 2:
            raise ProviderError("tts.bad_audio")
        for start in range(0, len(pcm), TTS_CHUNK_BYTES):
            yield pcm[start : start + TTS_CHUNK_BYTES]
