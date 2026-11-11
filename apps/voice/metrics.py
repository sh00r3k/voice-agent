"""Per-turn latency by link (from Pipecat frames), and event loop lag."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed

from apps.voice.processors import GUARDRAIL_METRIC, FragmentGuardrail
from apps.voice.resilient import ResilientLLMService, ResilientTTSService

logger = logging.getLogger(__name__)
_NANOS_PER_MS = 1_000_000


@dataclass(frozen=True)
class TurnTimings:
    """Milliseconds per link. None means that link did not run on this turn."""

    vad_ms: float | None
    stt_ms: float | None
    llm_first_token_ms: float
    llm_first_fragment_ms: float
    guardrail_ms: float
    tts_ms: float
    total_ms: float


class TurnMetricsObserver(BaseObserver):
    """Times one reply: from the context reaching the model to the first TTS audio."""

    def __init__(
        self, call_id: str, on_turn: Callable[[TurnTimings], None] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._call_id = call_id
        self._on_turn = on_turn
        self._reset_user()
        self._reset_reply()

    def _reset_user(self) -> None:
        self._vad_stopped: int | None = None
        self._vad_stop_ms: float | None = None
        self._final: int | None = None

    def _reset_reply(self) -> None:
        self._context: int | None = None
        self._first_token: int | None = None
        self._first_fragment: int | None = None
        self._guardrail_ms: float | None = None

    def _span(self, start: int | None, end: int) -> float | None:
        return None if start is None else max(0.0, (end - start) / _NANOS_PER_MS)

    def _finish(self, audio_at: int) -> None:
        context = self._context
        token = self._first_token
        fragment = self._first_fragment
        if context is None or token is None or fragment is None:
            return
        origin = self._vad_stopped or self._final or context
        timings = TurnTimings(
            vad_ms=self._vad_stop_ms,
            stt_ms=self._span(self._vad_stopped, self._final) if self._final else None,
            llm_first_token_ms=(token - context) / _NANOS_PER_MS,
            llm_first_fragment_ms=(fragment - context) / _NANOS_PER_MS,
            guardrail_ms=self._guardrail_ms or 0.0,
            tts_ms=(audio_at - fragment) / _NANOS_PER_MS,
            total_ms=(audio_at - origin) / _NANOS_PER_MS + (self._vad_stop_ms or 0.0),
        )
        self._reset_user()
        self._reset_reply()
        if self._on_turn is not None:
            self._on_turn(timings)
        self._log(timings)

    def _log(self, timings: TurnTimings) -> None:
        # The log allowlist has one numeric field, so each link is its own event.
        links = {
            "turn.vad": timings.vad_ms,
            "turn.stt": timings.stt_ms,
            "turn.llm_first_token": timings.llm_first_token_ms,
            "turn.llm_first_fragment": timings.llm_first_fragment_ms,
            "turn.guardrail": timings.guardrail_ms,
            "turn.tts": timings.tts_ms,
            "turn.total": timings.total_ms,
        }
        for event, value in links.items():
            if value is not None:
                logger.info(event, extra={"call_id": self._call_id, "duration_ms": round(value, 1)})

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        frame, source, at = data.frame, data.source, data.timestamp
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_stopped = at
            self._vad_stop_ms = frame.stop_secs * 1000
        elif isinstance(frame, TranscriptionFrame):
            self._final = at
        elif isinstance(frame, LLMContextFrame):
            self._reset_reply()
            self._context = at
        elif (
            isinstance(frame, MetricsFrame)
            and self._guardrail_ms is None
            and self._first_fragment is None
        ):
            for item in frame.data:
                if isinstance(item, ProcessingMetricsData) and item.processor == GUARDRAIL_METRIC:
                    self._guardrail_ms = item.value * 1000
        elif isinstance(frame, LLMTextFrame) and self._context is not None:
            if isinstance(source, ResilientLLMService) and self._first_token is None:
                self._first_token = at
            elif isinstance(source, FragmentGuardrail) and self._first_fragment is None:
                self._first_fragment = at
        elif (
            isinstance(frame, TTSAudioRawFrame)
            and isinstance(source, ResilientTTSService)
            and self._first_fragment is not None
        ):
            self._finish(at)


class LoopLagMonitor:
    """Measures how late the event loop wakes a sleeper: the voice worker's health signal."""

    def __init__(self, interval: float = 0.05) -> None:
        self._interval = interval
        self.samples_ms: list[float] = []

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            expected = loop.time() + self._interval
            await asyncio.sleep(self._interval)
            self.samples_ms.append(max(0.0, (loop.time() - expected) * 1000))


def percentile(samples: list[float], fraction: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]

