"""Redis-backed call state: turn buffer and worker capacity registry (ADR-0002)."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection
from typing import Any, Protocol

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

TURN_TTL_SECONDS = 2 * 60 * 60
WORKER_TTL_SECONDS = 15
# Long enough for telephony to open the media connection after the webhook answer.
RESERVATION_TTL_SECONDS = 30
DEFAULT_CALLS_PER_PROCESS = 6


# Seconds a live call stays counted without a heartbeat refresh: a slot whose release was lost
# (Redis down at hangup, a killed process) comes back on its own.
LIVE_TTL_SECONDS = WORKER_TTL_SECONDS


def _pending(worker_id: str) -> str:
    return f"voice:pending:{worker_id}"


def _live(worker_id: str) -> str:
    return f"voice:live:{worker_id}"


# Each script runs atomically in Redis, so no reader sees a count between two writes. Slots are
# never stored: they are the size of two sorted sets whose scores are expiry times taken from
# the Redis clock, so hosts with skewed clocks agree.
_NOW = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now)
"""

# KEYS: pending, live. ARGV: call id, capacity, reservation ttl. Returns 1 if the call holds a slot.
_RESERVE = _NOW + """
if redis.call('ZSCORE', KEYS[1], ARGV[1]) or redis.call('ZSCORE', KEYS[2], ARGV[1]) then
  return 1
end
if redis.call('ZCARD', KEYS[1]) + redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[2]) then
  return 0
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
return 1
"""

# KEYS: pending, live. ARGV: call id, live ttl. The slot moves from reserved to live in one step.
_CONFIRM = _NOW + """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZADD', KEYS[2], now + tonumber(ARGV[2]), ARGV[1])
return 1
"""

# KEYS: pending, live. ARGV: live ttl, call ids. Extends only calls still counted: XX never adds,
# so a refresh racing a release cannot bring the released slot back.
_REFRESH = _NOW + """
for i = 2, #ARGV do
  redis.call('ZADD', KEYS[2], 'XX', now + tonumber(ARGV[1]), ARGV[i])
end
return 1
"""

# KEYS: pending, live. ARGV: call id. Returns {is reserved, is live} after dropping expired.
_USAGE_OF = _NOW + """
return {redis.call('ZSCORE', KEYS[1], ARGV[1]) and 1 or 0,
        redis.call('ZSCORE', KEYS[2], ARGV[1]) and 1 or 0}
"""

# KEYS: pending, live. Returns {reserved, live} after dropping expired entries.
_USAGE = _NOW + """
return {redis.call('ZCARD', KEYS[1]), redis.call('ZCARD', KEYS[2])}
"""


class _Redis(Protocol):
    async def rpush(self, key: str, *values: str) -> Any: ...
    async def lrange(self, key: str, start: int, end: int) -> Any: ...
    async def expire(self, key: str, seconds: int) -> Any: ...
    async def delete(self, *keys: str) -> Any: ...
    async def set(self, key: str, value: str, ex: int | None = None) -> Any: ...
    async def get(self, key: str) -> Any: ...
    async def zrem(self, key: str, *members: str) -> Any: ...
    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...
    def scan_iter(self, match: str) -> Any: ...


class TurnBuffer:
    """Stores turns in Redis and degrades to memory, flagging that durability was lost."""

    def __init__(self, redis: _Redis, call_id: str) -> None:
        self._redis = redis
        self._key = f"voice:turns:{call_id}"
        self._call_id = call_id
        self._memory: list[dict[str, str]] = []
        self.degraded = False

    async def append(self, role: str, text: str) -> None:
        turn = {"role": role, "text": text}
        self._memory.append(turn)
        if self.degraded:
            return
        try:
            await self._redis.rpush(self._key, json.dumps(turn, ensure_ascii=False))
            await self._redis.expire(self._key, TURN_TTL_SECONDS)
        except RedisError:
            self.degraded = True
            logger.error(
                "call.turn_buffer_degraded",
                extra={"call_id": self._call_id, "error_code": "redis.unavailable"},
            )

    def turns(self) -> list[dict[str, str]]:
        return list(self._memory)

    async def clear(self) -> None:
        """Drop the Redis copy once the transcript is durable in Postgres."""
        try:
            await self._redis.delete(self._key)
        except RedisError:
            logger.warning(
                "call.turn_buffer_not_cleared",
                extra={"call_id": self._call_id, "error_code": "redis.unavailable"},
            )


async def load_turns(redis: _Redis, call_id: str) -> list[dict[str, str]]:
    """Read back the buffered turns of a call whose worker is gone."""
    raw = await redis.lrange(f"voice:turns:{call_id}", 0, -1)
    return [json.loads(item) for item in raw]


async def delete_turns(redis: _Redis, call_id: str) -> None:
    await redis.delete(f"voice:turns:{call_id}")


class WorkerRegistry:
    """Atomic capacity accounting, so two concurrent calls cannot take the last slot.

    A slot is either reserved (the webhook answered, media not yet open) or live. Both expire:
    a reservation if telephony never opens the media connection, a live call if the worker
    stops refreshing it. So a slot cannot leak forever, and no recount can overwrite one.
    """

    def __init__(self, redis: _Redis) -> None:
        self._redis = redis

    async def _run(self, script: str, worker_id: str, *args: Any) -> Any:
        return await self._redis.eval(script, 2, _pending(worker_id), _live(worker_id), *args)

    async def heartbeat(
        self,
        worker_id: str,
        capacity: int = DEFAULT_CALLS_PER_PROCESS,
        *,
        live: Collection[str] = (),
    ) -> None:
        """Advertise the worker and keep its live calls counted."""
        await self._redis.set(f"voice:worker:{worker_id}", str(capacity), ex=WORKER_TTL_SECONDS)
        await self._run(_REFRESH, worker_id, LIVE_TTL_SECONDS, *live)

    async def withdraw(self, worker_id: str) -> None:
        """Stop offering this worker, for example during a graceful shutdown."""
        await self._redis.delete(f"voice:worker:{worker_id}")

    async def is_alive(self, worker_id: str) -> bool:
        return await self._redis.get(f"voice:worker:{worker_id}") is not None

    async def reserve(self, call_id: str) -> str | None:
        """Take a slot on a live worker. Return its id, or None if there is no capacity.

        A retried webhook for a call that already holds a slot gets that slot again.
        """
        workers: list[tuple[str, int]] = []
        async for key in self._redis.scan_iter(match="voice:worker:*"):
            name = key.decode() if isinstance(key, bytes) else str(key)
            capacity = await self._redis.get(name)
            if capacity is not None:
                workers.append((name.removeprefix("voice:worker:"), int(capacity)))
        for worker_id, _capacity in workers:
            # The worker that holds the call already, if any, answers before a free one.
            reserved, live = await self.usage(worker_id, call_id)
            if reserved or live:
                return worker_id
        for worker_id, capacity in workers:
            if await self._run(_RESERVE, worker_id, call_id, capacity, RESERVATION_TTL_SECONDS):
                return worker_id
        return None

    async def cancel(self, worker_id: str, call_id: str) -> None:
        """Give back a reservation the call will not use."""
        await self._redis.zrem(_pending(worker_id), call_id)

    async def confirm(self, worker_id: str, call_id: str) -> None:
        """The media connection arrived: the reserved slot becomes a live one."""
        await self._run(_CONFIRM, worker_id, call_id, LIVE_TTL_SECONDS)

    async def release(self, worker_id: str, call_id: str) -> None:
        """The call ended on this worker."""
        await self._redis.zrem(_live(worker_id), call_id)

    async def usage(self, worker_id: str, call_id: str | None = None) -> tuple[int, int]:
        """Reserved and live slots of a worker, or whether ``call_id`` holds either one."""
        if call_id is None:
            reserved, live = await self._run(_USAGE, worker_id)
            return int(reserved), int(live)
        found = await self._run(_USAGE_OF, worker_id, call_id)
        return int(found[0]), int(found[1])

    async def pending(self, worker_id: str) -> int:
        return (await self.usage(worker_id))[0]
