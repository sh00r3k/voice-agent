"""Tool execution that survives a barge-in: one run per key, per call."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable, Coroutine
from typing import Any

from core.providers.base import ToolCall

TOOL_CLOSE_SECONDS = 5.0
ToolExecutor = Callable[[ToolCall, str], Coroutine[Any, Any, str]]


class DatabaseUnavailable(RuntimeError):
    """Postgres cannot take a write. Nothing may be promised to the caller."""


def tool_key(call: ToolCall) -> str:
    """Stable key for a call's name and arguments, also usable as an idempotency key."""
    canonical = json.dumps(
        {"name": call.name, "arguments": call.arguments}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class ToolRunner:
    """Keeps every result for the call. Waiters are shielded from an interruption.

    A failed run is forgotten, so the tool can be retried with the same idempotency key.
    """

    def __init__(self, execute: ToolExecutor) -> None:
        self._execute = execute
        self._tasks: dict[str, asyncio.Task[str]] = {}

    def start(self, call: ToolCall) -> asyncio.Task[str]:
        key = tool_key(call)
        task = self._tasks.get(key)
        if task is None:
            task = asyncio.create_task(self._execute(call, key))
            self._tasks[key] = task
            task.add_done_callback(lambda done: self._settle(key, done))
        return task

    def forget(self, key: str) -> None:
        """Allow a run again: its result was a read-back to confirm or a refusal to retry."""
        self._tasks.pop(key, None)

    def _settle(self, key: str, task: asyncio.Task[str]) -> None:
        # Retrieves the exception, so a waiter cancelled by a barge-in leaves no warning.
        if task.cancelled() or task.exception() is not None:
            self._tasks.pop(key, None)

    async def aclose(self) -> None:
        """At call end: let writes in flight finish, then cancel what is left."""
        pending = [task for task in self._tasks.values() if not task.done()]
        if not pending:
            return
        _, unfinished = await asyncio.wait(pending, timeout=TOOL_CLOSE_SECONDS)
        for task in unfinished:
            task.cancel()
        await asyncio.gather(*unfinished, return_exceptions=True)
