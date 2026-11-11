"""Pipecat frame processors that carry the product's call rules."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from apps.voice.resilient import (
    ReplyAbortedFrame,
    ReplyRegenerateFrame,
    ReplyRestartFrame,
    ReplyStoppedFrame,
)
from core.dialog.machine import TurnPlan
from core.guardrail.splitter import FragmentSplitter
from core.transfer import TransferReason

GUARDRAIL_METRIC = "guardrail"
# A canned line is spoken before the handover, or the caller would never hear it.
CANNED_PLAYBACK_LIMIT_SECONDS = 15.0

Guardrail = Callable[[str], str]
OnTransfer = Callable[[TransferReason], Awaitable[None]]
PlanTurn = Callable[[str], TurnPlan]
OnUtterance = Callable[[str], Awaitable[None]]
OnOptOut = Callable[[], Awaitable[None]]
Mask = Callable[[str], str]


class ReplyLifecycle(Protocol):
    def begin(self) -> None: ...
    def generated(self, end_id: int) -> None: ...
    def finish(self, *, interrupted: bool) -> None: ...
    def stopped(self) -> bool: ...


class Regenerator(Protocol):
    def claim_regeneration(self) -> str | None: ...
    def restart_reply(self) -> None: ...


class TransferGate(FrameProcessor):
    """Sends every utterance to the dialog machine, before the model can see it (AR-2).

    A canned line and a handover are decided here and never reach the model.
    """

    def __init__(
        self,
        plan: PlanTurn,
        on_transfer: OnTransfer,
        *,
        on_blocked: OnUtterance | None = None,
        playback_limit: float = CANNED_PLAYBACK_LIMIT_SECONDS,
        mask: Mask | None = None,
        on_opt_out: OnOptOut | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._plan = plan
        self._mask = mask
        self._on_opt_out = on_opt_out
        self._on_transfer = on_transfer
        self._on_blocked = on_blocked
        self._playback_limit = playback_limit
        self._pending: TransferReason | None = None
        self._handing_over = False
        self._canned_started = False
        self._limit_task: asyncio.Task[None] | None = None

    async def cleanup(self) -> None:
        await super().cleanup()  # type: ignore[no-untyped-call]
        await self._cancel_limit()

    async def _cancel_limit(self) -> None:
        if self._limit_task is not None and self._limit_task is not asyncio.current_task():
            await self.cancel_task(self._limit_task)
        self._limit_task = None

    async def _hand_over(self) -> None:
        reason, self._pending = self._pending, None
        await self._cancel_limit()
        if reason is not None:
            await self._on_transfer(reason)

    async def _after_limit(self) -> None:
        await asyncio.sleep(self._playback_limit)
        await self._hand_over()

    async def _speak_canned(self, text: str) -> None:
        # Whatever the model is saying now must not continue next to the code's answer.
        await self.push_frame(InterruptionFrame())
        await self.push_frame(TTSSpeakFrame(text))

    async def _route(self, frame: TranscriptionFrame, direction: FrameDirection) -> None:
        if self._handing_over:
            return  # The decision is made: nothing the caller says reaches the model.
        plan = self._plan(frame.text)
        if plan.heard is not None:
            frame.text = plan.heard  # Whatever is stored below holds only the screened words.
        if plan.opt_out:
            self._handing_over = True
            if self._on_opt_out is not None:
                await self._on_opt_out()
            return
        if plan.canned_reply is None and not plan.transfer.transfer:
            if plan.model_input is not None:
                frame.text = plan.model_input
                await self.push_frame(frame, direction)
            return
        if self._on_blocked is not None:
            await self._on_blocked(frame.text)
        if plan.canned_reply is not None:
            await self._speak_canned(plan.canned_reply)
        if not plan.transfer.transfer:
            return
        self._handing_over = True
        self._pending = plan.transfer.reason
        if plan.canned_reply is None or self._playback_limit <= 0:
            await self._hand_over()
            return
        self._canned_started = False
        self._limit_task = self.create_task(self._after_limit(), "transfer_playback_limit")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._canned_started = self._pending is not None
        elif isinstance(frame, BotStoppedSpeakingFrame) and self._canned_started:
            self._canned_started = False
            await self._hand_over()
        if isinstance(frame, TranscriptionFrame):
            await self._route(frame, direction)
            return
        if isinstance(frame, InterimTranscriptionFrame) and self._mask is not None:
            frame.text = self._mask(frame.text)
        await self.push_frame(frame, direction)


class FragmentGuardrail(FrameProcessor):
    """Releases model text to TTS one checked fragment at a time (VR-1).

    An empty result, or a stop reported by the reply, ends the reply: the model is cancelled
    upstream, and anything still buffered or arriving is dropped.
    """

    def __init__(
        self,
        guardrail: Guardrail,
        *,
        lifecycle: ReplyLifecycle | None = None,
        regenerator: Regenerator | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._guardrail = guardrail
        self._lifecycle = lifecycle
        self._regenerator = regenerator
        self._splitter = FragmentSplitter()
        self._stopped = False
        self._released = False
        self._awaiting_restart = False
        self._held: str | None = None

    def _reset(self) -> None:
        self._splitter = FragmentSplitter()
        self._stopped = False
        self._released = False
        self._awaiting_restart = False
        self._held = None

    def _reply_stopped(self) -> bool:
        return self._lifecycle is not None and self._lifecycle.stopped()

    async def _stop(self) -> None:
        self._stopped = True
        await self.push_frame(ReplyStoppedFrame(), FrameDirection.UPSTREAM)

    async def _release(self, fragment: str) -> None:
        started = time.perf_counter()
        checked = self._guardrail(fragment.strip())
        spent = time.perf_counter() - started
        # Pushed before the text, so the turn metrics see it before the fragment is released.
        await self.push_frame(
            MetricsFrame(data=[ProcessingMetricsData(processor=GUARDRAIL_METRIC, value=spent)])
        )
        stopped = self._reply_stopped()
        # Nothing was voiced yet: the model gets one more try before the replacement is heard.
        if stopped and not self._released and self._regenerator is not None:
            reason = self._regenerator.claim_regeneration()
            if reason is not None:
                self._held = checked
                self._awaiting_restart = True
                await self.push_frame(ReplyRegenerateFrame(reason), FrameDirection.UPSTREAM)
                return
        if checked:
            self._released = True
            await self.push_frame(LLMTextFrame(checked + " "))
        # An empty result with the reply still open: one fragment was dropped, for example an
        # offer on a service call. The reply goes on with the next fragment.
        if stopped or (not checked and self._lifecycle is None):
            await self._stop()

    async def _take(self, text: str) -> None:
        for fragment in self._splitter.feed(text):
            if self._stopped or self._awaiting_restart:
                return
            await self._release(fragment)

    async def _end_reply(self, frame: Frame, direction: FrameDirection) -> None:
        if self._awaiting_restart and self._held:
            # The model finished before the retry could start, so the replacement stands.
            await self.push_frame(LLMTextFrame(self._held + " "))
        for fragment in self._splitter.flush():
            if not self._stopped and not self._awaiting_restart:
                await self._release(fragment)
        self._reset()
        if self._lifecycle is not None:
            self._lifecycle.generated(frame.id)
        await self.push_frame(frame, direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._reset()
            if self._lifecycle is not None:
                self._lifecycle.finish(interrupted=True)
            await self.push_frame(frame, direction)
        elif isinstance(frame, ReplyAbortedFrame):
            self._splitter = FragmentSplitter()  # Never voice what the failed model left open.
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
            if self._lifecycle is not None:
                self._lifecycle.begin()
            await self.push_frame(frame, direction)
        elif isinstance(frame, ReplyRestartFrame):
            if self._regenerator is not None:
                self._regenerator.restart_reply()
            self._reset()
        elif isinstance(frame, LLMTextFrame):
            if not self._stopped and not self._awaiting_restart:
                await self._take(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._end_reply(frame, direction)
        else:
            await self.push_frame(frame, direction)
