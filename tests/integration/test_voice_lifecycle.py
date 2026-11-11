"""Call end, the reaper, and the telephony webhooks against a real Postgres."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool
from test_voice_state import MemoryRedis
from voice_dialog import permissive_dialog

from apps.api.app import ApiRuntime, call_uuid, create_api_app
from apps.voice.reaper import partitions_cover, reap_once
from apps.voice.session import CallSession
from apps.voice.state import WorkerRegistry
from apps.voice.store import CALL_ENDED_KIND, CallRef, create_callback_request, finish_call
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.providers.fakes import FakeLLM, FakeMediaProtocol, FakeSTT, FakeTelephony, FakeTTS
from core.providers.media import verify_media_token
from integration.test_voice_schema import insert_call, seed

pytestmark = pytest.mark.integration
SECRET = b"hook-secret"
TOKEN_SECRET = b"media-secret"


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


def pool_for(db: str, role: str) -> Iterator[ConnectionPool]:
    pool = ConnectionPool(make_conninfo(db, user=role), min_size=1, max_size=4, open=True)
    yield pool
    pool.close()


@pytest.fixture
def voice_pool(db: str) -> Iterator[ConnectionPool]:
    yield from pool_for(db, "app_voice")


@pytest.fixture
def reaper_pool(db: str) -> Iterator[ConnectionPool]:
    yield from pool_for(db, "app_reaper")


@pytest.fixture
def api_pool(db: str) -> Iterator[ConnectionPool]:
    yield from pool_for(db, "app_api")


def stale_started() -> datetime:
    return datetime.now(UTC) - timedelta(minutes=10)


def new_call(
    db: str, api_pool: ConnectionPool, *, started: datetime | None = None, worker: str = "w1"
) -> tuple[CallRef, str]:
    tenant, location = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with api_pool.connection() as conn, tenant_transaction(conn, tenant):
        call_id, started_at = insert_call(conn, tenant, location, started, worker)
    return CallRef(call_id, tenant, location, started_at), str(tenant)


def call_row(db: str, ref: CallRef) -> tuple[Any, ...]:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "SELECT status, end_reason, transcript, buffer_degraded FROM calls WHERE id = %s",
            (ref.call_id,),
        ).fetchone()
    assert row is not None
    return row


def jobs(db: str, call_id: UUID) -> list[tuple[Any, ...]]:
    with psycopg.connect(db) as admin:
        return admin.execute(
            "SELECT kind, dedupe_key FROM jobs WHERE dedupe_key = %s", (str(call_id),)
        ).fetchall()


# --- 3.6 finish -----------------------------------------------------------------------------


def test_finish_call_writes_transcript_and_job_in_one_transaction(
    db: str, voice_pool: ConnectionPool, api_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool)
    with voice_pool.connection() as conn:
        assert finish_call(
            conn,
            ref,
            status="completed",
            end_reason="caller_hangup",
            transcript=[{"role": "user", "text": "алло"}],
            buffer_degraded=False,
        )

    expected = ("completed", "caller_hangup", [{"role": "user", "text": "алло"}])
    assert call_row(db, ref)[:3] == expected
    assert jobs(db, ref.call_id) == [(CALL_ENDED_KIND, str(ref.call_id))]


def test_finish_failure_rolls_back_both_call_and_job(
    db: str, voice_pool: ConnectionPool, api_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool)

    with pytest.raises(psycopg.errors.CheckViolation), voice_pool.connection() as conn:
        finish_call(
            conn,
            ref,
            status="not_a_status",
            end_reason="x",
            transcript=[],
            buffer_degraded=False,
        )

    assert call_row(db, ref)[0] == "active"
    assert jobs(db, ref.call_id) == []


def test_only_one_closer_wins_and_one_job_is_created(
    db: str, voice_pool: ConnectionPool, api_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool)
    results = []
    for _ in range(2):
        with voice_pool.connection() as conn:
            results.append(
                finish_call(
                    conn, ref, status="completed", end_reason="x", transcript=[],
                    buffer_degraded=False,
                )
            )

    assert sorted(results) == [False, True]
    assert len(jobs(db, ref.call_id)) == 1


def test_callback_request_is_created_once_per_call(
    db: str, voice_pool: ConnectionPool, api_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool)
    for _ in range(2):
        with voice_pool.connection() as conn:
            create_callback_request(conn, ref, "busy")

    with psycopg.connect(db) as admin:
        assert admin.execute("SELECT count(*) FROM requests").fetchone() == (1,)


# --- 3.4 reaper -----------------------------------------------------------------------------


async def test_reaper_closes_call_of_a_dead_worker_from_the_buffer(
    db: str, api_pool: ConnectionPool, reaper_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool, started=stale_started())
    redis = MemoryRedis()
    redis.lists[f"voice:turns:{ref.call_id}"] = [json.dumps({"role": "user", "text": "алло"})]

    assert await reap_once(reaper_pool, redis) == 1

    status, reason, transcript, degraded = call_row(db, ref)
    assert (status, reason, degraded) == ("dropped", "worker_lost", False)
    assert transcript == [{"role": "user", "text": "алло"}]
    assert jobs(db, ref.call_id) == [(CALL_ENDED_KIND, str(ref.call_id))]
    assert f"voice:turns:{ref.call_id}" not in redis.lists or not redis.lists[
        f"voice:turns:{ref.call_id}"
    ]


async def test_reaper_leaves_calls_of_a_live_worker_alone(
    db: str, api_pool: ConnectionPool, reaper_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool, started=stale_started())
    redis = MemoryRedis()
    await WorkerRegistry(redis).heartbeat("w1", 6)

    assert await reap_once(reaper_pool, redis) == 0
    assert call_row(db, ref)[0] == "active"


async def test_reaper_keeps_call_when_heartbeat_returns_during_confirmation(
    db: str,
    api_pool: ConnectionPool,
    reaper_pool: ConnectionPool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref, _ = new_call(db, api_pool, started=stale_started())
    redis = MemoryRedis()

    async def restart_ends(_delay: float) -> None:
        await WorkerRegistry(redis).heartbeat("w1", 6)

    monkeypatch.setattr("apps.voice.reaper.asyncio.sleep", restart_ends)

    assert await reap_once(reaper_pool, redis) == 0
    assert call_row(db, ref)[0] == "active"


async def test_reaper_waits_for_a_fresh_call_to_connect(
    db: str, api_pool: ConnectionPool, reaper_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool)

    assert await reap_once(reaper_pool, MemoryRedis()) == 0
    assert call_row(db, ref)[0] == "active"


async def test_after_hours_mode_falls_back_to_a_telephony_message(
    api: ApiClient, db: str
) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE voice_settings SET forwarding_mode = 'after_hours'")
    await api.registry.heartbeat("w1", capacity=1)

    response = await api.post(started("+70000000001", "p1"))

    assert response.json()["fallback"] == {"action": "message"}


def test_partition_coverage_check(reaper_pool: ConnectionPool) -> None:
    assert partitions_cover(reaper_pool, datetime.now(UTC), 12)
    assert not partitions_cover(reaper_pool, datetime.now(UTC), 72)


async def test_reaper_flags_the_transcript_lost_when_redis_is_down(
    db: str, api_pool: ConnectionPool, reaper_pool: ConnectionPool
) -> None:
    ref, _ = new_call(db, api_pool, started=stale_started() - timedelta(hours=2), worker="ghost")

    class BrokenRedis(MemoryRedis):
        async def get(self, key: str) -> str | None:
            from redis.exceptions import ConnectionError

            raise ConnectionError("down")

        async def lrange(self, key: str, start: int, end: int) -> list[str]:
            from redis.exceptions import ConnectionError

            raise ConnectionError("down")

    # Past the hard limit a dead Redis must not keep the call open forever.
    assert await reap_once(reaper_pool, BrokenRedis()) == 1
    assert call_row(db, ref)[3] is True


# --- Session finalize ----------------------------------------------------------------------


async def test_session_finalize_marks_a_lost_media_connection_as_dropped(
    db: str, api_pool: ConnectionPool, voice_pool: ConnectionPool
) -> None:
    from test_voice_runtime import voice_settings

    from apps.voice.session import CallProviders

    ref, _ = new_call(db, api_pool)
    providers = CallProviders(
        llm=FakeLLM(),
        llm_fallback=None,
        tts=FakeTTS(),
        tts_fallback=None,
        stt=[FakeSTT()],
        telephony=FakeTelephony(),
        protocol=FakeMediaProtocol(),
    )
    session = CallSession(
        ref, voice_settings(), providers, MemoryRedis(), voice_pool, dialog=permissive_dialog()
    )
    await session.buffer.append("user", "алло")

    await session.finalize()

    status, reason, transcript, _ = call_row(db, ref)
    assert (status, reason) == ("dropped", "media_lost")
    assert transcript == [{"role": "user", "text": "алло"}]


# --- 2.2 and 2.7 webhooks ---------------------------------------------------------------------


def signed(body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
    raw = json.dumps(body).encode()
    return raw, {"x-telephony-signature": hmac.new(SECRET, raw, hashlib.sha256).hexdigest()}


def started(number: str, provider_id: str, *, diversion: bool = False) -> dict[str, Any]:
    return {
        "event": "call.started",
        "event_id": f"ev-{provider_id}-{uuid4()}",
        "call_id": provider_id,
        "to": number,
        "from": "+79990001122",
        "diversion": diversion,
        "started_at": datetime.now(UTC).isoformat(),
    }


def configure(db: str, tenant: UUID, location: UUID) -> None:
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO voice_settings (location_id, tenant_id, forwarded_number, "
            "transfer_target, forwarding_mode, greeting, disclosure) "
            "VALUES (%s, %s, '+70000000005', '+70000000009', 'busy', 'g', 'd')",
            (location, tenant),
        )


class ApiClient:
    def __init__(self, db: str, pool: ConnectionPool, token_secret: bytes = TOKEN_SECRET) -> None:
        self.redis = MemoryRedis()
        self.registry = WorkerRegistry(self.redis)
        app = create_api_app(
            ApiRuntime(SECRET, token_secret, pool, self.registry, "wss://{worker}/media")
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def post(self, body: dict[str, Any]) -> httpx.Response:
        raw, headers = signed(body)
        return await self.client.post("/webhooks/telephony", content=raw, headers=headers)


@pytest.fixture
def api(db: str, api_pool: ConnectionPool) -> ApiClient:
    return ApiClient(db, api_pool)


async def test_webhook_with_bad_signature_is_rejected(api: ApiClient) -> None:
    raw, _ = signed({"event": "call.ended"})
    response = await api.client.post(
        "/webhooks/telephony", content=raw, headers={"x-telephony-signature": "bad"}
    )
    assert response.status_code == 401


async def test_unknown_number_hangs_up_and_alerts(
    api: ApiClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR"):
        response = await api.post(started("+70000009999", "p1"))

    assert response.json() == {"action": "hangup", "reason": "unknown_number"}
    assert "alert.unknown_number" in caplog.text


async def test_a_number_without_voice_settings_hangs_up_before_reserving_a_worker(
    api: ApiClient, db: str, caplog: pytest.LogCaptureFixture
) -> None:
    seed(db, "a", "+70000000001")  # the number resolves, but nothing is configured for it
    await api.registry.heartbeat("w1", capacity=1)
    with caplog.at_level("ERROR"):
        response = await api.post(started("+70000000001", "p1"))

    assert response.json() == {"action": "hangup", "reason": "not_configured"}
    assert "alert.settings_missing" in caplog.text
    assert await api.registry.reserve("probe") == "w1"  # the only slot was not taken


async def test_known_number_connects_to_a_reserved_worker(api: ApiClient, db: str) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    await api.registry.heartbeat("w1", capacity=1)

    response = await api.post(started("+70000000001", "p1"))
    body = response.json()

    assert body["action"] == "connect"
    claims = verify_media_token(TOKEN_SECRET, body["token"])
    assert claims.tenant_id == tenant and claims.worker_id == "w1"
    assert body["url"] == "wss://w1/media"
    assert body["fallback"] == {"action": "transfer", "target": "+70000000009"}
    assert await api.redis.used("w1") == 1


async def test_retried_webhook_keeps_one_call_and_one_slot(api: ApiClient, db: str) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    await api.registry.heartbeat("w1", capacity=5)
    event = started("+70000000001", "p1")

    first = await api.post(event)
    second = await api.post(event)

    assert first.json()["call_id"] == second.json()["call_id"]
    assert await api.redis.used("w1") == 1
    with psycopg.connect(db) as admin:
        assert admin.execute("SELECT count(*) FROM calls").fetchone() == (1,)


async def test_no_capacity_transfers_and_alerts(
    api: ApiClient, db: str, caplog: pytest.LogCaptureFixture
) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)

    with caplog.at_level("ERROR"):
        response = await api.post(started("+70000000001", "p1"))

    assert response.json() == {"action": "transfer", "target": "+70000000009"}
    assert "alert.no_capacity" in caplog.text
    with psycopg.connect(db) as admin:
        assert admin.execute("SELECT status, transfer_reason FROM calls").fetchone() == (
            "transferred",
            "no_capacity",
        )


async def test_seventh_call_goes_to_the_other_worker(api: ApiClient, db: str) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    await api.registry.heartbeat("w1", capacity=6)
    for index in range(6):
        response = await api.post(started("+70000000001", f"p{index}"))
        assert response.json()["url"] == "wss://w1/media"
    await api.registry.heartbeat("w2", capacity=6)

    response = await api.post(started("+70000000001", "p7"))

    assert response.json()["url"] == "wss://w2/media"


async def test_returning_call_flag_reaches_the_token(api: ApiClient, db: str) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    await api.registry.heartbeat("w1", capacity=2)

    response = await api.post(started("+70000000001", "p1", diversion=True))

    claims = verify_media_token(TOKEN_SECRET, response.json()["token"])
    assert claims.returning_call is True


async def test_ended_webhook_records_telephony_end_without_closing_the_call(
    api: ApiClient, db: str
) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    configure(db, tenant, location)
    await api.registry.heartbeat("w1", capacity=1)
    await api.post(started("+70000000001", "p1"))

    response = await api.post(
        {"event": "call.ended", "event_id": "e2", "call_id": "p1", "to": "+70000000001"}
    )

    assert response.json() == {"action": "ack"}
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "SELECT status, telephony_ended_at IS NOT NULL FROM calls WHERE id = %s",
            (call_uuid("p1"),),
        ).fetchone()
    assert row == ("active", True)
