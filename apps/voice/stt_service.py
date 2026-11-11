"""Pipecat STT service over the SttSupervisor: reconnect, replay, no duplicates."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.stt_service import STTService

from apps.voice.stt import BoundedAudioQueue, SttSupervisor
from core.providers.base import STT

logger = logging.getLogger(__name__)

CALLER = "caller"
_STOP_SECONDS = 2.0


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SupervisedSTTService(STTService):
    """Feeds call audio to the supervisor and pushes what it recognizes as frames."""

    def __init__(
        self,
        providers: Sequence[STT],
        on_unavailable: Callable[[], Awaitable[None]],
        *,
        sample_rate: int = 8000,
        **kwargs: Any,
    ) -> None:
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._audio = BoundedAudioQueue()
        self._on_unavailable = on_unavailable
        self._supervisor = SttSupervisor(
            providers,
            self._audio,
            self._push_final,
            on_unavailable,
            on_interim=self._push_interim,
        )
        self._runner: asyncio.Task[None] | None = None

    async def _push_final(self, text: str) -> None:
        await self.push_frame(TranscriptionFrame(text=text, user_id=CALLER, timestamp=_now()))

    async def _push_interim(self, text: str) -> None:
        await self.push_frame(
            InterimTranscriptionFrame(text=text, user_id=CALLER, timestamp=_now())
        )

    async def _supervise(self) -> None:
        try:
            await self._supervisor.run()
        except Exception as error:
            # Recognition must never end the call silently: a person takes over instead.
            logger.error(
                "call.stt_supervisor_failed", extra={"error_code": type(error).__name__.lower()}
            )
            await self._on_unavailable()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._runner = self.create_task(self._supervise())

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        if self._runner is not None:
            self._audio.put(None)
            _, unfinished = await asyncio.wait({self._runner}, timeout=_STOP_SECONDS)
            if unfinished:
                await self.cancel_task(self._runner)
            self._runner = None

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        if self._runner is not None:
            await self.cancel_task(self._runner)
            self._runner = None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        self._audio.put(audio)
        yield None
