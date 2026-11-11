from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import fakeredis
from redis.exceptions import ConnectionError as RedisConnectionError

from apps.voice.state import _RESERVE, RESERVATION_TTL_SECONDS, TurnBuffer, WorkerRegistry
from apps.voice.stt import BoundedAudioQueue, SttSupervisor
from core.providers.base import ProviderError, Transcript
from core.providers.fakes import FakeSTT

# Bound at import: some tests patch asyncio.sleep, and the double must not call their patch.
_yield_to_loop = asyncio.sleep


class MemoryRedis:
    def __init__(self, failing: bool = False) -> None:
        self.failing = failing
        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        # Capacity runs as Lua scripts: a real interpreter executes them, not a Python copy.
        self.scripts = fakeredis.FakeAsyncRedis(decode_responses=True)

    def _check(self) -> None:
        if self.failing:
            raise RedisConnectionError("down")

    async def rpush(self, key: str, *values: str) -> int:
        self._check()
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        return self.lists.get(key, [])

    async def expire(self, key: str, seconds: int) -> bool:
        self._check()
        return True

    async def delete(self, *keys: str) -> int:
        for key in keys:
            self.values.pop(key, None)
            self.lists.pop(key, None)
        return len(keys)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.values[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object:
        self._check()
        await _yield_to_loop(0)  # Lets concurrent callers interleave between scripts.
        return await self.scripts.eval(script, numkeys, *keys_and_args)  # type: ignore[arg-type]

    async def zrem(self, key: str, *members: str) -> int:
        self._check()
        return int(await self.scripts.zrem(key, *members))

    async def zadd_expired(self, key: str, member: str) -> None:
        """Test hook: make an entry look expired without waiting for the clock."""
        await self.scripts.zadd(key, {member: 0})

    async def used(self, worker_id: str) -> int:
        return int(await self.scripts.zcard(f"voice:pending:{worker_id}")) + int(
            await self.scripts.zcard(f"voice:live:{worker_id}")
        )

    async def scan_iter(self, match: str) -> AsyncIterator[str]:
        for key in list(self.values):
            if key.startswith(match.rstrip("*")):
                yield key


def final(utterance: str, text: str) -> Transcript:
    return Transcript(utterance, text, True)


async def supervise(stt: list[FakeSTT], chunks: int = 1) -> tuple[list[str], list[int]]:
    heard: list[str] = []
    outages: list[int] = []
    audio = BoundedAudioQueue()
    for index in range(chunks):
        audio.put(f"a{index}".encode())

    async def on_final(text: str) -> None:
        heard.append(text)

    async def on_unavailable() -> None:
        outages.append(1)

    supervisor = SttSupervisor(stt, audio, on_final, on_unavailable)
    runner = asyncio.create_task(supervisor.run())
    await asyncio.sleep(0.01)
    audio.put(None)
    await asyncio.wait_for(runner, 1)
    return heard, outages


async def test_reconnect_replays_audio_and_does_not_duplicate_utterance() -> None:
    stt = FakeSTT(
        connections=[
            [final("u1", "да"), ProviderError("stt.dropped")],
            [final("u1", "да"), final("u2", "завтра")],
        ]
    )

    heard, outages = await supervise([stt], chunks=2)

    assert heard == ["да", "завтра"]
    assert outages == []
    assert stt.opened >= 2


async def test_unconfirmed_audio_is_resent_after_drop() -> None:
    stt = FakeSTT(connections=[[ProviderError("stt.dropped")], [final("u1", "да")]])

    heard, _ = await supervise([stt])

    assert heard == ["да"]
    assert stt.received[:2] == [b"a0", b"a0"]


async def test_fallback_provider_takes_over() -> None:
    primary = FakeSTT()
    fallback = FakeSTT(connections=[[final("u1", "алло")]])

    heard, outages = await supervise([primary, fallback])

    assert heard == ["алло"]
    assert outages == []


async def test_all_providers_down_reports_outage() -> None:
    _, outages = await supervise([FakeSTT(), FakeSTT()])
    assert outages == [1]


async def test_bounded_queue_drops_oldest() -> None:
    queue = BoundedAudioQueue(maxsize=2)
    for chunk in (b"1", b"2", b"3"):
        queue.put(chunk)

    assert queue.dropped == 1
    assert await queue.get() == b"2"


async def test_turn_buffer_degrades_to_memory_and_flags_loss() -> None:
    redis = MemoryRedis()
    buffer = TurnBuffer(redis, "c1")
    await buffer.append("user", "алло")
    redis.failing = True
    await buffer.append("assistant", "здравствуйте")

    assert buffer.degraded
    assert [turn["text"] for turn in buffer.turns()] == ["алло", "здравствуйте"]


async def test_registry_never_oversells_last_slot() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=6)

    results = await asyncio.gather(*(registry.reserve(f"c{i}") for i in range(10)))

    assert results.count("w1") == 6
    assert results.count(None) == 4


async def test_seventh_call_goes_to_another_worker() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=6)
    for index in range(6):
        assert await registry.reserve(f"c{index}") == "w1"
    await registry.heartbeat("w2", capacity=6)

    assert await registry.reserve("c7") == "w2"


async def test_release_frees_a_slot_and_withdrawn_worker_takes_no_calls() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    assert await registry.reserve("c1") == "w1"
    assert await registry.reserve("c2") is None
    await registry.confirm("w1", "c1")
    await registry.release("w1", "c1")
    assert await registry.reserve("c2") == "w1"
    await registry.cancel("w1", "c2")
    await registry.withdraw("w1")

    assert await registry.reserve("c3") is None


async def test_unconfirmed_reservation_expires() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    assert await registry.reserve("lost") == "w1"
    assert await registry.reserve("c2") is None
    # The media connection never arrives and the reservation runs out.
    await redis.zadd_expired("voice:pending:w1", "lost")

    assert await registry.reserve("c3") == "w1"


async def test_live_call_whose_release_was_lost_expires_without_refresh() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    assert await registry.reserve("c1") == "w1"
    await registry.confirm("w1", "c1")
    assert await registry.reserve("c2") is None
    # Redis was down at hangup: the worker stops refreshing a call it no longer has.
    await redis.zadd_expired("voice:live:w1", "c1")

    assert await registry.reserve("c2") == "w1"


async def test_confirmed_call_stays_counted_across_heartbeats() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    assert await registry.reserve("c1") == "w1"
    await registry.confirm("w1", "c1")

    await registry.heartbeat("w1", capacity=1, live=["c1"])

    assert await registry.reserve("c2") is None
    assert await registry.usage("w1") == (0, 1)


async def test_heartbeat_racing_a_reservation_does_not_free_its_slot() -> None:
    # The old recount read the reservations, then wrote the total: a reservation landing
    # between the two was overwritten and the worker took a call over capacity.
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)

    reserved, _ = await asyncio.gather(
        registry.reserve("c1"), registry.heartbeat("w1", capacity=1, live=[])
    )

    assert reserved == "w1"
    assert await registry.reserve("c2") is None


async def test_heartbeat_racing_a_release_does_not_bring_the_slot_back() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    assert await registry.reserve("c1") == "w1"
    await registry.confirm("w1", "c1")

    # The heartbeat took its list of live calls before c1 ended.
    await asyncio.gather(
        registry.release("w1", "c1"), registry.heartbeat("w1", capacity=1, live=["c1"])
    )

    assert await registry.usage("w1") == (0, 0)
    assert await registry.reserve("c2") == "w1"


async def test_retried_reservation_keeps_one_slot() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=2)
    await registry.heartbeat("w2", capacity=2)
    first = await registry.reserve("c1")
    assert first is not None
    await registry.confirm(first, "c1")

    assert await registry.reserve("c1") == first
    assert await redis.used("w1") + await redis.used("w2") == 1


async def test_retry_finds_the_worker_holding_the_call_after_another_frees_up() -> None:
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=1)
    await registry.heartbeat("w2", capacity=1)
    assert await registry.reserve("c0") == "w1"
    assert await registry.reserve("c1") == "w2"
    await registry.cancel("w1", "c0")  # w1 has room again and comes first in the scan.

    assert await registry.reserve("c1") == "w2"
    assert await redis.used("w1") == 0


async def test_reserve_script_counts_a_call_once_per_worker() -> None:
    # The scan-then-reserve check can race a concurrent retry: the script holds the line.
    redis = MemoryRedis()
    registry = WorkerRegistry(redis)
    await registry.heartbeat("w1", capacity=2)
    assert await registry._run(_RESERVE, "w1", "c1", 2, RESERVATION_TTL_SECONDS) == 1
    await registry.confirm("w1", "c1")

    assert await registry._run(_RESERVE, "w1", "c1", 2, RESERVATION_TTL_SECONDS) == 1
    assert await registry.usage("w1") == (0, 1)
