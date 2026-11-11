"""Assembles one call's Pipecat pipeline.

Order matters for two rules. The assistant aggregator sits after the output transport, so
history holds only what the transport played. The echo gate sits before the user aggregator,
so the bot's own voice cannot start a user turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger as loguru
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from apps.voice.dialog import CallDialog
from apps.voice.processors import (
    FragmentGuardrail,
    OnOptOut,
    OnTransfer,
    OnUtterance,
    TransferGate,
)
from apps.voice.reaction import Reactor

_WORD = re.compile(r"[а-яёa-z0-9]+")
_ECHO_OVERLAP = 0.8
# A one-word "угу" during playback is agreement, not an interruption.
BARGE_IN_MIN_WORDS = 2


@dataclass
class SpeechTracker:
    """Words of the fragments released to TTS and not yet finished playing."""

    words: set[str] = field(default_factory=set)

    def add(self, fragment: str) -> None:
        self.words.update(_WORD.findall(fragment.lower()))

    def clear(self) -> None:
        self.words.clear()

    def is_echo(self, transcript: str) -> bool:
        heard = _WORD.findall(transcript.lower())
        if not heard or not self.words:
            return False
        return sum(word in self.words for word in heard) / len(heard) >= _ECHO_OVERLAP


class EchoGate(FrameProcessor):
    """Drops transcripts that repeat what the bot is saying right now."""

    def __init__(self, tracker: SpeechTracker, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tracker = tracker

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._tracker.clear()
        if isinstance(
            frame, TranscriptionFrame | InterimTranscriptionFrame
        ) and self._tracker.is_echo(frame.text):
            return
        await self.push_frame(frame, direction)


def silence_framework_logs() -> None:
    """Pipecat logs transcripts and replies through loguru, which SR-1 forbids."""
    loguru.remove()


class DraftTap(FrameProcessor):
    """Hands the caller's drafts and sentences to the reactor, which prepares a recap."""

    def __init__(self, reactor: Reactor, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._reactor = reactor

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            self._reactor.draft(frame.text)
        elif isinstance(frame, TranscriptionFrame):
            self._reactor.sentence(frame.text)
        await self.push_frame(frame, direction)


class DisclosureGate(FrameProcessor):
    """Speaks the mandatory disclosure before the reply until it was played in full."""

    def __init__(self, disclosure: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._disclosure = disclosure

    def _confirmed(self, context: LLMContext) -> bool:
        return any(
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and self._disclosure in str(message.get("content"))
            for message in context.get_messages()
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not self._confirmed(frame.context):
            await self.push_frame(TTSSpeakFrame(self._disclosure))
        await self.push_frame(frame, direction)


class PlaybackTracker(FrameProcessor):
    """Sits after the output transport, so it learns what was actually played.

    The opening disclosures count once playback finished uninterrupted, and so does a reply:
    the transport releases a reply's end frame only after that reply's audio.
    """

    def __init__(self, dialog: CallDialog, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._dialog = dialog

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._dialog.opening_played(interrupted=False)
        elif isinstance(frame, InterruptionFrame):
            self._dialog.opening_played(interrupted=True)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._dialog.played(frame.id)
        await self.push_frame(frame, direction)


@dataclass
class CallPipeline:
    pipeline: Pipeline
    context: LLMContext
    tracker: SpeechTracker
    user: LLMUserAggregator
    assistant: LLMAssistantAggregator


def build_call_pipeline(
    *,
    llm: FrameProcessor,
    tts: FrameProcessor,
    output: FrameProcessor,
    dialog: CallDialog,
    on_transfer: OnTransfer,
    system_prompt: str,
    speech_timeout: float = 0.6,
    before: list[FrameProcessor] | None = None,
    disclosure: str | None = None,
    vad: VADAnalyzer | None = None,
    on_blocked: OnUtterance | None = None,
    on_opt_out: OnOptOut | None = None,
    reactor: Reactor | None = None,
) -> CallPipeline:
    """Build the chain. ``before`` holds the media input and STT stages."""
    context = LLMContext(messages=[{"role": "system", "content": system_prompt}])
    strategies = UserTurnStrategies(
        start=[MinWordsUserTurnStartStrategy(min_words=BARGE_IN_MIN_WORDS)],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=speech_timeout)],
    )
    pair = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(user_turn_strategies=strategies, vad_analyzer=vad),
    )
    tracker = SpeechTracker()

    def track(fragment: str) -> str:
        checked = dialog.guard(fragment)
        tracker.add(checked)
        return checked

    pipeline = Pipeline(
        [
            *(before or []),
            EchoGate(tracker),
            *([DraftTap(reactor)] if reactor is not None else []),
            TransferGate(
                dialog.plan,
                on_transfer,
                on_blocked=on_blocked,
                mask=dialog.mask_partial,
                on_opt_out=on_opt_out,
            ),
            pair.user(),
            *([DisclosureGate(disclosure)] if disclosure else []),
            llm,
            FragmentGuardrail(track, lifecycle=dialog, regenerator=dialog),
            tts,
            output,
            PlaybackTracker(dialog),
            pair.assistant(),
        ]
    )
    return CallPipeline(pipeline, context, tracker, pair.user(), pair.assistant())
