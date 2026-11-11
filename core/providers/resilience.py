"""Racing a primary LLM against a fallback for the first token."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from core.providers.base import LLM, ChatMessage, ProviderError, ToolCall


@dataclass(frozen=True)
class LlmPolicy:
    filler_after: float = 0.7
    no_answer_after_filler: float = 1.5
    stall: float = 1.5


@dataclass(frozen=True)
class FirstToken:
    stream: AsyncIterator[str | ToolCall]
    token: str | ToolCall
    used_fallback: bool


async def close_stream(stream: AsyncIterator[str | ToolCall]) -> None:
    close = getattr(stream, "aclose", None)
    if close is not None:
        with contextlib.suppress(RuntimeError, ProviderError):
            await close()


async def race_first_token(
    primary: LLM,
    fallback: LLM | None,
    messages: Sequence[ChatMessage],
    policy: LlmPolicy,
    on_filler: Callable[[], Awaitable[None]],
) -> FirstToken | None:
    """Return the first model to answer. The fallback starts when the primary is slow or fails.

    Returns None when no model answered in time. Every losing stream is cancelled.
    """
    loop = asyncio.get_running_loop()
    attempts: dict[asyncio.Task[str | ToolCall], tuple[AsyncIterator[str | ToolCall], bool]] = {}

    def launch(llm: LLM, is_fallback: bool) -> None:
        stream = llm.stream(messages)
        attempts[asyncio.ensure_future(anext(stream))] = (stream, is_fallback)

    launch(primary, False)
    filler_at = loop.time() + policy.filler_after
    deadline: float | None = None
    fallback_started = False
    winner: FirstToken | None = None
    try:
        while True:
            for task, (stream, is_fallback) in attempts.items():
                if task.done() and not task.cancelled() and task.exception() is None:
                    winner = FirstToken(stream, task.result(), is_fallback)
                    return winner

            now = loop.time()
            pending = [task for task in attempts if not task.done()]
            filler_due = deadline is None and now >= filler_at
            if filler_due:
                await on_filler()
                deadline = now + policy.no_answer_after_filler
            if (filler_due or not pending) and not fallback_started:
                fallback_started = True
                if fallback is not None:
                    launch(fallback, True)
                    if deadline is None:
                        deadline = filler_at + policy.no_answer_after_filler
            pending = [task for task in attempts if not task.done()]
            if not pending or (deadline is not None and now >= deadline):
                return None
            wake = deadline if deadline is not None else filler_at
            await asyncio.wait(
                pending, timeout=max(0.0, wake - now), return_when=asyncio.FIRST_COMPLETED
            )
    finally:
        for task, (stream, _) in attempts.items():
            if winner is not None and stream is winner.stream:
                continue
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await close_stream(stream)
