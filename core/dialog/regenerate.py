"""Run one model reply through the guardrail, regenerating while the budget allows it."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable

from core.dialog.machine import DialogMachine
from core.guardrail.models import Action, Hit, ReplyState
from core.guardrail.splitter import FragmentSplitter

Generate = Callable[[str | None], AsyncIterator[str]]
Emit = Callable[[str], Awaitable[None]]


async def run_reply(
    machine: DialogMachine,
    generate: Generate,
    emit: Emit,
    *,
    budget_seconds: float = 0.5,
    max_regenerations: int = 1,
) -> ReplyState:
    """Stream a reply. A replacement before any audio can be retried with the rule as reason.

    Once a fragment has been emitted the caller has heard it, so no retry can take it back and
    the replacement stands. The reason is a rule id, never call content.
    """
    deadline = time.monotonic() + budget_seconds
    discarded: list[Hit] = []
    reason: str | None = None
    attempts = 0
    while True:
        can_retry = attempts < max_regenerations and time.monotonic() < deadline
        reply = machine.begin_reply()
        reply.discarded_hits = list(discarded)
        retry = await _attempt(machine, generate(reason), reply, emit, can_retry=can_retry)
        if not retry:
            return reply
        attempts += 1
        discarded.extend(reply.hits)
        reason = ",".join(h.rule_id for h in reply.hits if h.action is Action.REPLACE)


async def _attempt(
    machine: DialogMachine,
    stream: AsyncIterator[str],
    reply: ReplyState,
    emit: Emit,
    *,
    can_retry: bool,
) -> bool:
    """Returns True when the attempt was abandoned, silently, in favor of a regeneration."""
    splitter = FragmentSplitter()
    emitted = False

    async def release(fragment: str) -> bool | None:
        nonlocal emitted
        result = machine.engine.check_fragment(fragment, reply)
        if result.stop_stream and can_retry and not emitted:
            return True
        if result.text:
            await emit(result.text)
            emitted = True
        return False if result.stop_stream else None

    try:
        async for chunk in stream:
            for fragment in splitter.feed(chunk):
                outcome = await release(fragment)
                if outcome is not None:
                    return outcome
        for fragment in splitter.flush():
            outcome = await release(fragment)
            if outcome is not None:
                return outcome
        return False
    finally:
        # Also on a barge-in that cancels us inside emit(): the stream is parked at a yield and
        # would hold its provider connection until garbage collection.
        await _close(stream)


async def _close(stream: AsyncIterator[str]) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()
