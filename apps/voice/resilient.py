"""Pipecat services that hold the product's failover rules for LLM and TTS."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    SystemFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.tts_service import TTSService

from apps.voice.reaction import Reactor
from apps.voice.tools import DatabaseUnavailable, ToolRunner
from core.providers.base import LLM, TTS, ChatMessage, ProviderError, ToolCall
from core.providers.resilience import FirstToken, LlmPolicy, close_stream, race_first_token

SAMPLE_RATE = 8000
MAX_TOOL_ROUNDS = 3
OnExhausted = Callable[[], Awaitable[None]]
_LAST_SENTENCE_END = re.compile(r".*[.!?…](?=\s|$)", re.DOTALL)


@dataclass
class ReplyAbortedFrame(DataFrame):
    """The model failed mid-reply: text not yet released to TTS must be discarded."""


@dataclass
class ReplyStoppedFrame(SystemFrame):
    """The guardrail ended this reply: stop the model now and drop what it would still say."""


@dataclass
class ReplyRegenerateFrame(SystemFrame):
    """The guardrail replaced a reply nobody has heard: try once more, naming the rule."""

    reason: str = ""


@dataclass
class ReplyRestartFrame(DataFrame):
    """Sent in stream order: text after this frame belongs to the regenerated attempt."""


def _audio_frame(audio: bytes, context_id: str) -> TTSAudioRawFrame:
    return TTSAudioRawFrame(
        audio=audio, sample_rate=SAMPLE_RATE, num_channels=1, context_id=context_id
    )


_DATA_TAGS = re.compile(r"</?external_data>")


def _spoken(content: str) -> str:
    return _DATA_TAGS.sub("", content).strip()


def _released_text(emitted: str) -> str:
    match = _LAST_SENTENCE_END.match(emitted)
    return match.group(0).strip() if match else ""


class ResilientLLMService(LLMService):
    """Filler at 700 ms, parallel fallback, mid-reply continuation, then a person.

    An InterruptionFrame cancels this processing task, which cancels the provider streams.
    """

    def __init__(
        self,
        primary: LLM,
        fallback: LLM | None,
        on_exhausted: OnExhausted,
        *,
        filler: bytes = b"",
        policy: LlmPolicy | None = None,
        tools: ToolRunner | None = None,
        on_database_unavailable: OnExhausted | None = None,
        reactor: Reactor | None = None,
        context: Callable[[list[ChatMessage]], list[ChatMessage]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._primary = primary
        self._fallback = fallback
        self._on_exhausted = on_exhausted
        self._filler = filler
        self._policy = policy or LlmPolicy()
        self._tools = tools
        self._on_database_unavailable = on_database_unavailable or on_exhausted
        self._reply_task: asyncio.Task[None] | None = None
        self._stop_requested = False
        self._regenerate: str | None = None
        self._in_progress: list[ChatMessage] = []
        self._reactor = reactor
        self._context = context
        self._reaction: asyncio.Task[str | None] | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, ReplyRegenerateFrame):
            # The attempt may just have ended; `_generate` then proceeds without a retry.
            if self._reply_task is not None:
                self._regenerate = frame.reason
                self._reply_task.cancel()
            return
        if isinstance(frame, ReplyStoppedFrame):
            # A system frame: it arrives while _generate is blocked on the provider stream.
            if self._reply_task is not None:
                self._stop_requested = True
                self._reply_task.cancel()
            return
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        messages = [
            ChatMessage(str(message["role"]), str(message["content"]))
            for message in frame.context.get_messages()
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        ]
        if self._context is not None:
            messages = self._context(messages)
        await self.push_frame(LLMFullResponseStartFrame())
        await self._generate(messages)
        await self.push_frame(LLMFullResponseEndFrame())

    async def _generate(self, messages: list[ChatMessage]) -> None:
        conversation = messages
        while True:
            self._stop_requested = False
            self._regenerate = None
            self._in_progress = conversation
            self._reply_task = self.create_task(self._reply(conversation), "reply_stream")
            try:
                await self._reply_task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                expected = self._stop_requested or self._regenerate is not None
                if not expected or (current is not None and current.cancelling()):
                    raise
            finally:
                self._reply_task = None
            if self._regenerate is None:
                return
            await self.push_frame(ReplyRestartFrame())
            conversation = [
                *self._in_progress,
                ChatMessage(
                    "system",
                    f"Предыдущая версия ответа отклонена правилом {self._regenerate}. "
                    "Ответь иначе, без этого утверждения.",
                ),
            ]

    async def _play_filler(self) -> None:
        if self._reaction is not None:
            await self._speak_reaction(wait=1.8)
            return
        await self.push_frame(_audio_frame(self._filler, "filler"))

    async def _speak_reaction(self, wait: float) -> None:
        """Say the prepared recap as the first text of this reply: guardrail and TTS follow."""
        task, self._reaction = self._reaction, None
        if task is None:
            return
        try:
            recap = await asyncio.wait_for(asyncio.shield(task), wait)
        except (TimeoutError, asyncio.CancelledError):
            task.cancel()
            return
        if recap:
            await self.push_frame(LLMTextFrame(recap.rstrip() + " "))

    async def _reply(self, messages: list[ChatMessage]) -> None:
        if self._reactor is not None and messages and messages[-1].role == "user":
            self._reaction = self._reactor.take(_spoken(messages[-1].content))
            if self._reaction is not None and self._reaction.done():
                await self._speak_reaction(wait=0)  # prepared while the caller spoke
        for _ in range(MAX_TOOL_ROUNDS):
            started = await race_first_token(
                self._primary, self._fallback, messages, self._policy, self._play_filler
            )
            if started is None:
                await self._on_exhausted()
                return
            try:
                result = await self._stream(messages, started)
            except DatabaseUnavailable:
                await self._on_database_unavailable()
                return
            if result is None:
                return
            messages = [*messages, ChatMessage("tool", result)]
            self._in_progress = messages
        await self._on_exhausted()

    async def _run_tool(self, call: ToolCall) -> str:
        """Run a tool under a shield: an interruption here must not cancel or repeat it."""
        if self._tools is None:
            return "tool_failed"
        task = self._tools.start(call)
        done, _ = await asyncio.wait({task}, timeout=self._policy.filler_after)
        if not done:
            await self._play_filler()
        try:
            return await asyncio.shield(task)
        except ProviderError:
            return "tool_failed"

    async def _stream(self, messages: list[ChatMessage], started: FirstToken) -> str | None:
        """Stream a reply. Return a tool's result when the model called one, else None."""
        stream: AsyncIterator[str | ToolCall] = started.stream
        used_fallback = started.used_fallback
        emitted = ""
        token: str | ToolCall = started.token
        try:
            while True:
                if isinstance(token, ToolCall):
                    return await self._run_tool(token)
                emitted += token
                await self.push_frame(LLMTextFrame(token))
                try:
                    async with asyncio.timeout(self._policy.stall):
                        token = await anext(stream)
                except StopAsyncIteration:
                    return None
                except (ProviderError, TimeoutError):
                    await self.push_frame(ReplyAbortedFrame())
                    if used_fallback or self._fallback is None:
                        await self._on_exhausted()
                        return None
                    used_fallback = True
                    await close_stream(stream)
                    released = _released_text(emitted)
                    resumed = list(messages)
                    if released:
                        resumed.append(ChatMessage("assistant", released))
                    stream = self._fallback.stream(resumed)
                    emitted = released + " " if released else ""
                    try:
                        async with asyncio.timeout(self._policy.stall):
                            token = await anext(stream)
                    except (StopAsyncIteration, ProviderError, TimeoutError):
                        await self._on_exhausted()
                        return None
        finally:
            await close_stream(stream)


class ResilientTTSService(TTSService):
    """Synthesizes a whole fragment before releasing it, so a failure voices no part of it."""

    def __init__(
        self,
        primary: TTS,
        fallback: TTS | None,
        on_exhausted: OnExhausted,
        *,
        canned: bytes = b"",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            push_start_frame=True, push_stop_frames=True, sample_rate=SAMPLE_RATE, **kwargs
        )
        self._providers = [tts for tts in (primary, fallback) if tts is not None]
        self._on_exhausted = on_exhausted
        self._canned = canned

    def can_generate_metrics(self) -> bool:
        return True

    async def _synthesize(self, text: str) -> list[bytes] | None:
        for provider in self._providers:
            try:
                return [chunk async for chunk in provider.synthesize(text)]
            except ProviderError:
                continue
        return None

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        audio = await self._synthesize(text.strip())
        if audio is None:
            yield _audio_frame(self._canned, context_id)
            await self._on_exhausted()
            return
        for chunk in audio:
            yield _audio_frame(chunk, context_id)
