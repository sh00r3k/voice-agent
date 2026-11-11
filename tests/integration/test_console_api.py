from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

import apps.console.app as console_app
from apps.console.app import COOKIE, create_app
from apps.console.auth import hash_password
from apps.console.config import ConsoleConfig
from apps.console.fakes import FakePorts
from apps.console.ports import (
    CallRecord,
    PackField,
    Recording,
    RequestRecord,
    TranscriptTurn,
)
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.metering.minutes import record_call_usage

pytestmark = pytest.mark.integration

PASSWORD = "synthetic-pass-1"
HASH = hash_password(PASSWORD)
SECRET = "t" * 40
NOW = datetime(2026, 11, 3, 10, 0, tzinfo=UTC)
TRANSCRIPT_TEXT = "синтетическая реплика"
FORWARDED = "+79990000001"


@dataclass
class World:
    db: str
    ports: FakePorts
    root: TestClient
    tenant_a: UUID
    tenant_b: UUID
    branch_1: UUID
    branch_2: UUID
    branch_b: UUID
    call_1: UUID
    call_2: UUID
    call_b: UUID
    operator_id: UUID

    def client(self, email: str, password: str = PASSWORD) -> TestClient:
        client = TestClient(self.root.app, base_url="https://testserver")
        response = client.post("/api/login", json={"email": email, "password": password})
        assert response.status_code == 200, response.text
        return client

    def audit(self) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.db) as admin:
            return admin.execute(
                "SELECT user_id, action, call_id, reason FROM audit_log ORDER BY id"
            ).fetchall()


def _insert(admin: psycopg.Connection, sql: Any, params: tuple[Any, ...]) -> UUID:
    row = admin.execute(sql, params).fetchone()
    assert row is not None
    value: UUID = row[0]
    return value


def _call(call_id: UUID, location: UUID, *, started: datetime = NOW) -> CallRecord:
    return CallRecord(
        id=call_id,
        location_id=location,
        started_at=started,
        ended_at=started + timedelta(minutes=2),
        caller="+79991112233",
        outcome="transferred",
        transfer_summary="Синтетическая сводка",
        has_recording=True,
    )


def _request(location: UUID, reconciliation: str, status: str = "open") -> RequestRecord:
    return RequestRecord(
        id=uuid4(),
        location_id=location,
        call_id=None,
        created_at=NOW,
        contact="+79994445566",
        topic="Запись на приём",
        reason="Система записи недоступна",
        status=status,
        reconciliation=reconciliation,
    )


@pytest.fixture
def world(database_url: str) -> Iterator[World]:
    migrate(database_url)
    with psycopg.connect(database_url) as admin:
        tenant_a = _insert(admin, "INSERT INTO tenants (name) VALUES (%s) RETURNING id", ("A",))
        tenant_b = _insert(admin, "INSERT INTO tenants (name) VALUES (%s) RETURNING id", ("B",))
        add_location = "INSERT INTO locations (tenant_id, name) VALUES (%s, %s) RETURNING id"
        branch_1 = _insert(admin, add_location, (tenant_a, "Филиал 1"))
        branch_2 = _insert(admin, add_location, (tenant_a, "=Филиал 2"))
        branch_b = _insert(admin, add_location, (tenant_b, "Чужой"))
        admin.execute(
            "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
            (tenant_a, branch_1, FORWARDED),
        )
        add_user = (
            "INSERT INTO users (tenant_id, email, password_hash, role) "
            "VALUES (%s, %s, %s, %s) RETURNING id"
        )
        operator_id = _insert(admin, add_user, (tenant_a, "op@a.test", HASH, "operator"))
        _insert(admin, add_user, (tenant_a, "lost@a.test", HASH, "operator"))
        _insert(admin, add_user, (tenant_a, "mgr@a.test", HASH, "manager"))
        _insert(admin, add_user, (tenant_a, "owner@a.test", HASH, "owner"))
        _insert(admin, add_user, (tenant_b, "owner@b.test", HASH, "owner"))
        admin.execute(
            "INSERT INTO user_locations (tenant_id, user_id, location_id) VALUES (%s, %s, %s)",
            (tenant_a, operator_id, branch_1),
        )

    ports = FakePorts()
    call_1, call_2, call_b = uuid4(), uuid4(), uuid4()
    ports.add_call(tenant_a, _call(call_1, branch_1))
    ports.add_call(tenant_a, _call(call_2, branch_2))
    ports.add_call(tenant_b, _call(call_b, branch_b))
    for call_id in (call_1, call_2, call_b):
        ports.transcripts[call_id] = [TranscriptTurn("bot", TRANSCRIPT_TEXT)]
        ports.recordings[call_id] = Recording(b"synthetic-audio", "audio/wav")
    ports.packs[branch_1] = [PackField("greeting", "Приветствие", "Здравствуйте")]

    config = ConsoleConfig(make_conninfo(database_url, user="app_api"), SECRET)
    with TestClient(create_app(config, ports), base_url="https://testserver") as root:
        yield World(
            database_url,
            ports,
            root,
            tenant_a,
            tenant_b,
            branch_1,
            branch_2,
            branch_b,
            call_1,
            call_2,
            call_b,
            operator_id,
        )


# Sign-in


def test_login_sets_protected_cookie(world: World) -> None:
    response = world.root.post(
        "/api/login", json={"email": "OP@a.test", "password": PASSWORD}
    )
    assert response.status_code == 200
    assert response.json()["role"] == "operator"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie


@pytest.mark.parametrize(
    ("email", "password"), [("op@a.test", "wrong"), ("nobody@a.test", PASSWORD)]
)
def test_failed_login_is_indistinguishable(world: World, email: str, password: str) -> None:
    response = world.root.post("/api/login", json={"email": email, "password": password})
    assert response.status_code == 401
    assert response.json() == {"detail": "invalid_credentials"}


@pytest.mark.parametrize(
    "path",
    ["/api/me", "/api/calls", "/api/requests", "/api/report", "/api/usage/export?period=2026-11"],
)
def test_anonymous_is_refused(world: World, path: str) -> None:
    assert TestClient(world.root.app, base_url="https://testserver").get(path).status_code == 401


def test_every_api_route_but_login_refuses_the_anonymous(world: World) -> None:
    """A route that loses its session dependency in a refactor must fail here, not in prod."""
    from fastapi.routing import APIRoute

    open_paths = {"/api/login", "/api/logout"}
    client = TestClient(world.root.app, base_url="https://testserver")
    checked = []
    def flat(routes: list[Any]) -> Iterator[Any]:
        # FastAPI >= 0.16x keeps an included router as one entry; its routes are inside.
        for route in routes:
            nested = getattr(route, "original_router", None)
            yield from flat(nested.routes) if nested is not None else [route]

    for route in flat(world.root.app.routes):
        if not isinstance(route, APIRoute) or not route.path.startswith("/api/"):
            continue
        if route.path in open_paths:
            continue
        path = route.path
        for name in route.param_convertors:
            path = path.replace(f"{{{name}}}", str(uuid4()))
        for method in route.methods:
            response = client.request(method, path, headers={"Origin": "https://testserver"})
            assert response.status_code == 401, (method, route.path, response.status_code)
            checked.append((method, route.path))
    assert len(checked) >= 13, checked


def test_forged_cookie_is_refused(world: World) -> None:
    client = TestClient(world.root.app, base_url="https://testserver")
    client.cookies.set(COOKIE, "e30=.deadbeef")
    assert client.get("/api/me").status_code == 401


def test_role_downgrade_applies_to_live_session(world: World) -> None:
    client = world.client("mgr@a.test")
    assert client.get("/api/report").status_code == 200
    with psycopg.connect(world.db) as admin:
        admin.execute("UPDATE users SET role = 'operator' WHERE email = 'mgr@a.test'")
    assert client.get("/api/report").status_code == 403


# Branch scope (spec: Роли)


def test_operator_list_contains_only_own_branch(world: World) -> None:
    items = world.client("op@a.test").get("/api/calls").json()["items"]
    assert [item["id"] for item in items] == [str(world.call_1)]


def test_operator_asking_for_other_branch_is_refused(world: World) -> None:
    client = world.client("op@a.test")
    assert client.get(f"/api/calls?location_id={world.branch_2}").status_code == 403
    assert client.get(f"/api/requests?location_id={world.branch_2}").status_code == 403


def test_operator_cannot_open_other_branch_call(world: World) -> None:
    client = world.client("op@a.test")
    assert client.get(f"/api/calls/{world.call_2}").status_code == 404
    response = client.post(f"/api/calls/{world.call_2}/transcript", json={"reason": "проверка"})
    assert response.status_code == 404
    assert TRANSCRIPT_TEXT not in response.text
    assert world.audit() == []


def test_operator_without_branches_sees_nothing(world: World) -> None:
    assert world.client("lost@a.test").get("/api/calls").json()["items"] == []


def test_manager_sees_every_branch(world: World) -> None:
    items = world.client("mgr@a.test").get("/api/calls").json()["items"]
    assert {item["id"] for item in items} == {str(world.call_1), str(world.call_2)}


def test_tenant_owner_cannot_reach_other_tenant(world: World) -> None:
    client = world.client("owner@a.test")
    assert client.get(f"/api/calls/{world.call_b}").status_code == 404
    assert client.get(f"/api/calls?location_id={world.branch_b}").json()["items"] == []
    assert client.get(f"/api/settings?location_id={world.branch_b}").status_code == 404


@pytest.mark.parametrize(
    ("email", "report", "export", "settings"),
    [
        ("op@a.test", 403, 403, 403),
        ("mgr@a.test", 200, 403, 200),
        ("owner@a.test", 200, 200, 200),
    ],
)
def test_section_access_by_role(
    world: World, email: str, report: int, export: int, settings: int
) -> None:
    client = world.client(email)
    assert client.get("/api/report").status_code == report
    assert client.get("/api/usage/export?period=2026-11").status_code == export
    assert client.get(f"/api/settings?location_id={world.branch_1}").status_code == settings


def test_list_masks_caller_number(world: World) -> None:
    item = world.client("op@a.test").get("/api/calls").json()["items"][0]
    assert item["caller"] == "•••2233"


# Access journal (SR-5)


@pytest.mark.parametrize("kind", ["transcript", "recording"])
@pytest.mark.parametrize("body", [{}, {"reason": None}, {"reason": ""}, {"reason": "   "}])
def test_content_without_reason_is_refused(
    world: World, kind: str, body: dict[str, Any]
) -> None:
    client = world.client("op@a.test")
    response = client.post(f"/api/calls/{world.call_1}/{kind}", json=body)
    assert response.status_code == 400
    assert response.json() == {"detail": "reason_required"}
    assert TRANSCRIPT_TEXT not in response.text
    assert world.audit() == []


@pytest.mark.parametrize(
    ("kind", "action", "needle"),
    [
        ("transcript", "call.transcript.view", TRANSCRIPT_TEXT),
        ("recording", "call.recording.view", "synthetic-audio"),
    ],
)
def test_content_with_reason_is_journaled(
    world: World, kind: str, action: str, needle: str
) -> None:
    client = world.client("op@a.test")
    response = client.post(
        f"/api/calls/{world.call_1}/{kind}", json={"reason": " жалоба клиента "}
    )
    assert response.status_code == 200
    assert needle in response.text
    assert world.audit() == [(world.operator_id, action, world.call_1, "жалоба клиента")]


def test_journal_failure_returns_no_content(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise psycopg.OperationalError("journal down")

    monkeypatch.setattr(console_app, "record_access", broken)
    client = world.client("op@a.test")
    response = client.post(f"/api/calls/{world.call_1}/transcript", json={"reason": "проверка"})
    assert response.status_code == 503
    assert TRANSCRIPT_TEXT not in response.text


def test_journal_entry_rolls_back_when_transcript_is_missing(world: World) -> None:
    del world.ports.transcripts[world.call_1]
    client = world.client("op@a.test")
    response = client.post(f"/api/calls/{world.call_1}/transcript", json={"reason": "проверка"})
    assert response.status_code == 404
    assert world.audit() == []


def test_logs_hold_no_call_content_or_contact(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    world.root.post("/api/login", json={"email": "nobody@a.test", "password": "pw-secret"})
    client = world.client("op@a.test")
    client.post(f"/api/calls/{world.call_1}/transcript", json={"reason": "причина-метка"})
    console = [r for r in caplog.records if r.name.startswith("apps.console")]
    assert {r.getMessage() for r in console} == {
        "console.login_failed",
        "console.transcript_viewed",
    }
    for needle in ("nobody@a.test", "pw-secret", "причина-метка", TRANSCRIPT_TEXT):
        assert needle not in caplog.text


# Requests


def test_request_shows_contact_topic_and_reason(world: World) -> None:
    record = _request(world.branch_1, "none")
    world.ports.add_request(world.tenant_a, record)
    item = world.client("op@a.test").get("/api/requests").json()["items"][0]
    assert item["contact"] == record.contact
    assert item["topic"] == record.topic
    assert item["reason"] == record.reason
    assert item["manual_booking_blocked"] is None


@pytest.mark.parametrize(
    ("status", "blocked"),
    [
        ("unknown", "reconciliation_unknown"),
        ("confirmed", "already_booked"),
        ("new_status_from_m4", "reconciliation_pending"),
    ],
)
def test_manual_booking_is_closed_until_reconciliation_ends(
    world: World, status: str, blocked: str
) -> None:
    record = _request(world.branch_1, status)
    world.ports.add_request(world.tenant_a, record)
    client = world.client("op@a.test")
    assert client.get("/api/requests").json()["items"][0]["manual_booking_blocked"] == blocked
    response = client.post(f"/api/requests/{record.id}/manual-booking")
    assert response.status_code == 409
    assert response.json() == {"detail": blocked}
    assert world.ports.requests[record.id][1].status == "open"


@pytest.mark.parametrize("status", ["none", "not_found", "unresolved"])
def test_manual_booking_after_reconciliation(world: World, status: str) -> None:
    record = _request(world.branch_1, status)
    world.ports.add_request(world.tenant_a, record)
    response = world.client("op@a.test").post(f"/api/requests/{record.id}/manual-booking")
    assert response.status_code == 200
    assert world.ports.requests[record.id][1].status == "done"


def test_manual_booking_uses_atomic_port_check(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconciliation can start after the read: the port's verdict wins over the read."""
    record = _request(world.branch_1, "none")
    world.ports.add_request(world.tenant_a, record)
    client = world.client("op@a.test")
    original = world.ports.get_request

    def stale(conn: psycopg.Connection, request_id: UUID) -> RequestRecord | None:
        found = original(conn, request_id)
        world.ports.requests[record.id] = (
            world.tenant_a,
            replace(record, reconciliation="unknown"),
        )
        return found

    monkeypatch.setattr(world.ports, "get_request", stale)
    response = client.post(f"/api/requests/{record.id}/manual-booking")
    assert response.status_code == 409


def test_operator_cannot_book_in_other_branch(world: World) -> None:
    record = _request(world.branch_2, "none")
    world.ports.add_request(world.tenant_a, record)
    client = world.client("op@a.test")
    assert client.post(f"/api/requests/{record.id}/manual-booking").status_code == 404
    assert world.ports.requests[record.id][1].status == "open"


# Settings


def test_transfer_target_equal_to_forwarded_number_is_refused(world: World) -> None:
    response = world.client("mgr@a.test").put(
        "/api/settings/transfer-target",
        json={"location_id": str(world.branch_1), "e164": FORWARDED},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "transfer_target_is_forwarded_number"}
    assert world.branch_1 not in world.ports.transfer_targets


def test_transfer_target_saved_and_shown_in_checklist(world: World) -> None:
    client = world.client("mgr@a.test")
    url = f"/api/settings?location_id={world.branch_1}"
    before = {i["id"]: i["done"] for i in client.get(url).json()["connection"]["checklist"]}
    assert before == {
        "number_assigned": True,
        "transfer_target_set": False,
        "test_call_received": True,
    }
    response = client.put(
        "/api/settings/transfer-target",
        json={"location_id": str(world.branch_1), "e164": "+79990000002"},
    )
    assert response.status_code == 204
    body = client.get(url).json()
    assert body["transfer_target"] == "+79990000002"
    assert all(item["done"] for item in body["connection"]["checklist"])


@pytest.mark.parametrize("bad", ["89990000002", "+0123456", "abc"])
def test_malformed_transfer_target_is_refused(world: World, bad: str) -> None:
    response = world.client("mgr@a.test").put(
        "/api/settings/transfer-target",
        json={"location_id": str(world.branch_1), "e164": bad},
    )
    assert response.status_code == 422


def test_operator_cannot_change_settings(world: World) -> None:
    response = world.client("op@a.test").put(
        "/api/settings/transfer-target",
        json={"location_id": str(world.branch_1), "e164": "+79990000002"},
    )
    assert response.status_code == 403


def test_only_fields_allowed_by_pack_change(world: World) -> None:
    client = world.client("owner@a.test")
    refused = client.put(
        "/api/settings/pack",
        json={"location_id": str(world.branch_1), "values": {"system_prompt": "x"}},
    )
    assert refused.status_code == 422
    assert world.ports.packs[world.branch_1][0].value == "Здравствуйте"
    done = client.put(
        "/api/settings/pack",
        json={"location_id": str(world.branch_1), "values": {"greeting": "Добрый день"}},
    )
    assert done.status_code == 204
    assert world.ports.packs[world.branch_1][0].value == "Добрый день"


# Minutes


def _record(
    world: World,
    tenant: UUID,
    location: UUID,
    *,
    call_id: UUID | None = None,
    started: datetime = NOW,
    seconds: int = 120,
    transferred_after: int | None = None,
) -> bool:
    transferred = None if transferred_after is None else started + timedelta(
        seconds=transferred_after
    )
    voice = make_conninfo(world.db, user="app_voice")
    with psycopg.connect(voice, autocommit=True) as conn, tenant_transaction(conn, tenant):
        return record_call_usage(
            conn,
            tenant_id=tenant,
            location_id=location,
            call_id=call_id or uuid4(),
            started_at=started,
            ended_at=started + timedelta(seconds=seconds),
            transferred_at=transferred,
        )


def test_transferred_call_bills_only_bot_time(world: World) -> None:
    _record(world, world.tenant_a, world.branch_1, seconds=600, transferred_after=30)
    usage = world.client("mgr@a.test").get("/api/report?period=2026-11").json()["usage"]
    assert usage == [
        {
            "location_id": str(world.branch_1),
            "location": "Филиал 1",
            "calls": 1,
            "bot_seconds": 30,
            "billed_minutes": 1,
        }
    ]


def test_usage_is_summed_per_branch_and_period(world: World) -> None:
    _record(world, world.tenant_a, world.branch_1, seconds=90)
    _record(world, world.tenant_a, world.branch_1, seconds=45)
    _record(world, world.tenant_a, world.branch_2, seconds=60)
    _record(
        world,
        world.tenant_a,
        world.branch_1,
        started=datetime(2026, 10, 15, tzinfo=UTC),
        seconds=999,
    )
    usage = world.client("mgr@a.test").get("/api/report?period=2026-11").json()["usage"]
    by_branch = {row["location_id"]: row for row in usage}
    assert by_branch[str(world.branch_1)]["bot_seconds"] == 135
    assert by_branch[str(world.branch_1)]["billed_minutes"] == 3
    assert by_branch[str(world.branch_2)]["billed_minutes"] == 1


def test_call_at_moscow_month_start_lands_in_new_month(world: World) -> None:
    edge = datetime(2026, 10, 31, 21, 30, tzinfo=UTC)
    _record(world, world.tenant_a, world.branch_1, started=edge, seconds=60)
    client = world.client("mgr@a.test")
    assert len(client.get("/api/report?period=2026-11").json()["usage"]) == 1
    assert client.get("/api/report?period=2026-10").json()["usage"] == []


def test_redelivered_call_is_counted_once(world: World) -> None:
    call_id = uuid4()
    assert _record(world, world.tenant_a, world.branch_1, call_id=call_id, seconds=60)
    assert not _record(world, world.tenant_a, world.branch_1, call_id=call_id, seconds=500)
    usage = world.client("mgr@a.test").get("/api/report?period=2026-11").json()["usage"]
    assert usage[0]["bot_seconds"] == 60


def test_usage_is_isolated_between_tenants(world: World) -> None:
    _record(world, world.tenant_b, world.branch_b, seconds=60)
    assert world.client("mgr@a.test").get("/api/report?period=2026-11").json()["usage"] == []


def test_usage_without_tenant_context_returns_nothing(world: World) -> None:
    _record(world, world.tenant_a, world.branch_1, seconds=60)
    with psycopg.connect(make_conninfo(world.db, user="app_api"), autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM usage_minutes").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM user_locations").fetchone() == (0,)


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO usage_minutes (tenant_id, location_id, call_id, started_at, bot_seconds) "
        "VALUES (current_tenant(), gen_random_uuid(), gen_random_uuid(), now(), 1)",
        "UPDATE usage_minutes SET bot_seconds = 0",
        "DELETE FROM usage_minutes",
    ],
)
def test_console_role_cannot_write_minutes(world: World, statement: Any) -> None:
    api = make_conninfo(world.db, user="app_api")
    with (
        psycopg.connect(api, autocommit=True) as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
        tenant_transaction(conn, world.tenant_a),
    ):
        conn.execute(statement)


@pytest.mark.parametrize("table", ["usage_minutes", "user_locations"])
def test_new_tables_force_rls_and_belong_to_owner(world: World, table: str) -> None:
    with psycopg.connect(world.db) as admin:
        row = admin.execute(
            "SELECT relrowsecurity, relforcerowsecurity, relowner::regrole::text "
            "FROM pg_class WHERE relname = %s",
            (table,),
        ).fetchone()
    assert row == (True, True, "app_owner")


def test_export_is_csv_with_neutralized_formula(world: World) -> None:
    _record(world, world.tenant_a, world.branch_2, seconds=61)
    response = world.client("owner@a.test").get("/api/usage/export?period=2026-11")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.splitlines()
    assert lines[0] == "period,location,calls,bot_seconds,billed_minutes"
    assert lines[1] == "2026-11,'=Филиал 2,1,61,2"


def test_bad_period_is_refused(world: World) -> None:
    assert world.client("mgr@a.test").get("/api/report?period=2026-13").status_code == 422


def test_report_counts_calls(world: World) -> None:
    body = world.client("mgr@a.test").get("/api/report?period=2026-11").json()
    assert body["stats"] == {"total": 2, "transferred": 2, "requests_created": 0}


# Static front end


def test_pages_carry_security_headers(world: World) -> None:
    response = world.root.get("/")
    assert response.status_code == 200
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert world.client("op@a.test").get("/api/me").headers["cache-control"] == "no-store"


def test_call_card_with_summary_is_journaled_without_requiring_a_reason(world: World) -> None:
    client = world.client("op@a.test")
    assert client.get(f"/api/calls/{world.call_1}").json()["transfer_summary"]
    assert world.audit() == [(world.operator_id, "call.summary.view", world.call_1, None)]


def test_call_card_reason_is_stored_when_given(world: World) -> None:
    client = world.client("op@a.test")
    assert client.get(f"/api/calls/{world.call_1}?reason=жалоба").status_code == 200
    assert world.audit()[0][3] == "жалоба"


def test_onboarding_assigns_branches_and_the_operator_gets_exactly_those(world: World) -> None:
    owner = world.client("owner@a.test")
    response = owner.put(
        f"/api/users/{world.operator_id}/locations", json={"location_ids": [str(world.branch_2)]}
    )
    assert response.status_code == 204
    operator = world.client("op@a.test")
    assert [i["id"] for i in operator.get("/api/calls").json()["items"]] == [str(world.call_2)]


def test_user_locations_reject_a_branch_of_another_tenant(world: World) -> None:
    owner = world.client("owner@a.test")
    response = owner.put(
        f"/api/users/{world.operator_id}/locations", json={"location_ids": [str(world.branch_b)]}
    )
    assert response.status_code == 404


def test_operator_cannot_assign_branches(world: World) -> None:
    operator = world.client("op@a.test")
    response = operator.put(
        f"/api/users/{world.operator_id}/locations", json={"location_ids": [str(world.branch_1)]}
    )
    assert response.status_code == 403
