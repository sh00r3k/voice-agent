"""Speech recognition supervision: reconnect, replay unconfirmed audio, never duplicate."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

from core.providers.base import STT, ProviderError

MAX_BUFFER_CHUNKS = 500


class BoundedAudioQueue:
    """Keeps the newest audio: under backpressure stale chunks are dropped, never the call."""

    def __init__(self, maxsize: int = MAX_BUFFER_CHUNKS) -> None:
        self._chunks: deque[bytes | None] = deque(maxlen=maxsize)
        self._ready = asyncio.Event()
        self.dropped = 0

    def put(self, chunk: bytes | None) -> None:
        if len(self._chunks) == self._chunks.maxlen:
            self.dropped += 1
        self._chunks.append(chunk)
        self._ready.set()

    async def get(self) -> bytes | None:
        while not self._chunks:
            self._ready.clear()
            await self._ready.wait()
        return self._chunks.popleft()


class SttSupervisor:
    """Runs recognition across providers. ``None`` in the audio queue ends the stream."""

    def __init__(
        self,
        providers: Sequence[STT],
        audio: BoundedAudioQueue,
        on_final: Callable[[str], Awaitable[None]],
        on_unavailable: Callable[[], Awaitable[None]],
        *,
        on_interim: Callable[[str], Awaitable[None]] | None = None,
        reconnects_per_provider: int = 1,
    ) -> None:
        self._providers = providers
        self._audio = audio
        self._on_final = on_final
        self._on_unavailable = on_unavailable
        self._on_interim = on_interim
        self._reconnects = reconnects_per_provider
        self._unconfirmed: deque[bytes] = deque(maxlen=MAX_BUFFER_CHUNKS)
        self._seen: set[str] = set()
        self._finished = False
        self._progress = False

    async def _stream(self) -> AsyncIterator[bytes]:
        # A copy: the provider may fail while replay is still in progress.
        for chunk in list(self._unconfirmed):
            yield chunk
        while True:
            live = await self._audio.get()
            if live is None:
                self._finished = True
                return
            self._unconfirmed.append(live)
            yield live

    async def _consume(self, provider: STT) -> None:
        async for transcript in provider.transcribe(self._stream()):
            if not transcript.is_final:
                if self._on_interim is not None:
                    await self._on_interim(transcript.text)
                continue
            self._progress = True
            self._unconfirmed.clear()
            if transcript.utterance_id in self._seen:
                continue
            self._seen.add(transcript.utterance_id)
            await self._on_final(transcript.text)

    async def run(self) -> None:
        for provider in self._providers:
            failures = 0
            while failures <= self._reconnects:
                self._progress = False
                try:
                    await self._consume(provider)
                    if self._finished:
                        return
                except ProviderError:
                    pass
                # A drop after a recognized phrase is a new incident, not a repeat of the last.
                failures = 0 if self._progress else failures + 1
        await self._on_unavailable()
