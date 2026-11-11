"""Closes calls whose worker died, from the turn buffer Redis still holds (python -m)."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import redis.asyncio as aioredis
from psycopg_pool import ConnectionPool
from redis.exceptions import RedisError

from apps.voice.alerts import raise_alert
from apps.voice.state import WORKER_TTL_SECONDS, delete_turns, load_turns
from apps.voice.store import CallRef, finish_call
from core.security.allowlist import enforce_from_env
from core.security.logs import configure_logging

logger = logging.getLogger(__name__)

SWEEP_SECONDS = 30
STALE_AFTER_SECONDS = 120
# A worker drains for at most an hour: past this age the call has no live owner anyway.
HARD_LIMIT_SECONDS = 2 * 60 * 60
_MONTHS_OF_COVERAGE = 6
# A missing heartbeat key can also mean a Redis restart. One heartbeat interval later a live
# worker has written it again, so the second look separates the two.
CONFIRM_DELAY_SECONDS = WORKER_TTL_SECONDS / 3 + 1
# finish_call identifies a call by id and start; closing it does not need the location.
_NO_LOCATION = UUID(int=0)


class WorkerProbe:
    """Whether a worker still heartbeats. Unknown while Redis is down."""

    def __init__(self, redis: Any) -> None:
        self._redis = redis

    async def alive(self, worker_id: str | None) -> bool | None:
        if worker_id is None:
            return False
        try:
            return await self._redis.get(f"voice:worker:{worker_id}") is not None
        except RedisError:
            return None


def _list_stale(pool: ConnectionPool, batch: int) -> list[tuple[Any, ...]]:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT call_id, tenant_id, started_at, worker_id, telephony_ended "
            "FROM stale_calls(%s, %s)",
            (batch, STALE_AFTER_SECONDS),
        ).fetchall()



def _close(
    pool: ConnectionPool,
    ref: CallRef,
    end_reason: str,
    turns: list[dict[str, str]],
    degraded: bool,
) -> bool:
    with pool.connection() as conn:
        return finish_call(
            conn,
            ref,
            status="dropped",
            end_reason=end_reason,
            transcript=turns,
            buffer_degraded=degraded,
        )


async def reap_once(
    pool: ConnectionPool,
    redis: Any,
    *,
    batch: int = 200,
    confirm_delay: float = CONFIRM_DELAY_SECONDS,
) -> int:
    """Close abandoned calls. Return how many this sweep closed."""
    probe = WorkerProbe(redis)
    closed = 0
    now = datetime.now(UTC)
    candidates: list[tuple[Any, ...]] = []
    needs_confirmation = False
    for row in await asyncio.to_thread(_list_stale, pool, batch):
        _, _, started_at, worker_id, telephony_ended = row
        alive = await probe.alive(worker_id)
        overdue = now - started_at > timedelta(seconds=HARD_LIMIT_SECONDS)
        # While Redis is down a live worker cannot be told apart from a dead one: wait.
        if not overdue and alive is not False:
            continue
        candidates.append(row)
        needs_confirmation = needs_confirmation or (not overdue and not telephony_ended)
    if needs_confirmation and confirm_delay > 0:
        await asyncio.sleep(confirm_delay)
    for call_id, tenant_id, started_at, worker_id, telephony_ended in candidates:
        overdue = now - started_at > timedelta(seconds=HARD_LIMIT_SECONDS)
        # The telephony side saying the call ended is proof on its own.
        if not overdue and not telephony_ended and await probe.alive(worker_id) is not False:
            continue
        try:
            turns, degraded = await load_turns(redis, str(call_id)), False
        except RedisError:
            turns, degraded = [], True

        ref = CallRef(call_id, tenant_id, _NO_LOCATION, started_at)
        end_reason = "telephony_ended" if telephony_ended else "worker_lost"

        if await asyncio.to_thread(_close, pool, ref, end_reason, turns, degraded):
            closed += 1
            logger.warning("call.reaped", extra={"call_id": str(call_id)})
            try:
                await delete_turns(redis, str(call_id))
            except RedisError:
                logger.warning("call.reaped_buffer_kept", extra={"call_id": str(call_id)})
    return closed


def partitions_cover(pool: ConnectionPool, today: datetime, months: int) -> bool:
    year, month = today.year, today.month
    for _ in range(months):
        month += 1
        if month > 12:
            year, month = year + 1, 1
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT to_regclass(%s)", (f"calls_{year:04d}_{month:02d}",)
        ).fetchone()
    return row is not None and row[0] is not None


async def _sweep(pool: ConnectionPool, redis: Any) -> None:
    await reap_once(pool, redis)
    if not await asyncio.to_thread(
        partitions_cover, pool, datetime.now(UTC), _MONTHS_OF_COVERAGE
    ):
        raise_alert("alert.calls_partitions_low")


async def _run() -> None:
    pool = ConnectionPool(os.environ["DATABASE_URL_REAPER"], min_size=1, max_size=2, open=True)
    redis: Any = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    while True:
        try:
            await _sweep(pool, redis)
        except Exception as error:
            logger.error("call.reaper_failed", extra={"error_code": type(error).__name__.lower()})
        await asyncio.sleep(SWEEP_SECONDS)


def main() -> None:
    configure_logging()
    enforce_from_env(os.environ)
    asyncio.run(_run())


if __name__ == "__main__":
    main()
