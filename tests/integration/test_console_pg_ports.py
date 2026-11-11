"""The console against the real tables of M2, M3 and M4, under the app_api role."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from apps.console.app import MANUAL_BOOKING_ALLOWED, create_app
from apps.console.auth import hash_password
from apps.console.config import ConsoleConfig
from apps.console.pg_ports import PgPorts
from apps.console.ports import ManualBooking, TransferTargetUpdate
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.packs.loader import load_pack, manifest_digest
from core.packs.schema import Customizable

pytestmark = pytest.mark.integration

PASSWORD = "synthetic-pass-2"
HASH = hash_password(PASSWORD)
NOW = datetime.now(UTC).replace(microsecond=0)
FORWARDED = "+79990000001"
PACK_DIR = Path(__file__).parents[2] / "packs" / "reference"


def _one(admin: psycopg.Connection, query: Any, params: tuple[Any, ...]) -> UUID:
    row = admin.execute(query, params).fetchone()
    assert row is not None
    value: UUID = row[0]
    return value


@dataclass
class Db:
    url: str
    tenant_a: UUID
    tenant_b: UUID
    branch_1: UUID
    branch_2: UUID
    branch_b: UUID
    operator_id: UUID

    def call(
        self,
        tenant: UUID,
        location: UUID,
        *,
        status: str = "completed",
        transcript: list[dict[str, str]] | None = None,
        phone: str = "+79991112233",
    ) -> UUID:
        call_id = uuid4()
        with psycopg.connect(self.url) as admin:
            customer = _one(
                admin,
                "INSERT INTO customers (tenant_id, phone) VALUES (%s, %s) "
                "ON CONFLICT (tenant_id, phone) DO UPDATE SET phone = EXCLUDED.phone "
                "RETURNING id",
                (tenant, phone),
            )
            admin.execute(
                "INSERT INTO calls (id, tenant_id, location_id, customer_id, started_at, ended_at,"
                " status, transfer_reason, transcript) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    call_id,
                    tenant,
                    location,
                    customer,
                    NOW,
                    NOW + timedelta(minutes=1),
                    status,
                    "caller_request" if status == "transferred" else None,
                    None if transcript is None else Jsonb(transcript),
                ),
            )
        return call_id

    def booking_request(
        self, call_id: UUID, *, status: str, booking_status: str | None
    ) -> UUID:
        with psycopg.connect(self.url) as admin:
            booking_id = None
            if booking_status is not None:
                booking_id = _one(
                    admin,
                    "INSERT INTO bookings (tenant_id, call_id, operation, idempotency_key, "
                    "provider, slot_id, service_id, location_id, resource_id, starts_at, ends_at, "
                    "contact_name, contact_phone, status, external_id) VALUES "
                    "(%s, %s, 'create', %s, 'fake', 's', 'v', 'l', 'r', now(), now(), "
                    "'Синтетика', '+79994445566', %s, %s) RETURNING id",
                    (
                        self.tenant_a,
                        call_id,
                        uuid4().hex,
                        booking_status,
                        "ext" if booking_status == "confirmed" else None,
                    ),
                )
            return _one(
                admin,
                "INSERT INTO booking_requests (tenant_id, call_id, dedupe_key, booking_id, "
                "contact_name, contact_phone, topic, status) VALUES "
                "(%s, %s, %s, %s, 'Синтетика', '+79994445566', 'booking.create', %s) RETURNING id",
                (self.tenant_a, call_id, uuid4().hex, booking_id, status),
            )

    def api(self) -> psycopg.Connection:
        return psycopg.connect(make_conninfo(self.url, user="app_api"), autocommit=True)


@pytest.fixture
def db(database_url: str) -> Db:
    migrate(database_url)
    with psycopg.connect(database_url) as admin:
        add_tenant = "INSERT INTO tenants (name) VALUES (%s) RETURNING id"
        add_location = "INSERT INTO locations (tenant_id, name) VALUES (%s, %s) RETURNING id"
        tenant_a = _one(admin, add_tenant, ("A",))
        tenant_b = _one(admin, add_tenant, ("B",))
        branch_1 = _one(admin, add_location, (tenant_a, "Филиал 1"))
        branch_2 = _one(admin, add_location, (tenant_a, "Филиал 2"))
        branch_b = _one(admin, add_location, (tenant_b, "Чужой"))
        operator_id = _one(
            admin,
            "INSERT INTO users (tenant_id, email, password_hash, role) "
            "VALUES (%s, 'op@a.test', %s, 'operator') RETURNING id",
            (tenant_a, HASH),
        )
        admin.execute(
            "INSERT INTO user_locations (tenant_id, user_id, location_id) VALUES (%s, %s, %s)",
            (tenant_a, operator_id, branch_1),
        )
        admin.execute(
            "INSERT INTO voice_settings (location_id, tenant_id, forwarded_number, "
            "transfer_target, forwarding_mode, greeting, disclosure) "
            "VALUES (%s, %s, %s, '+79990000002', 'busy', 'Здравствуйте', 'Вы говорите с ботом')",
            (branch_1, tenant_a, FORWARDED),
        )
    return Db(database_url, tenant_a, tenant_b, branch_1, branch_2, branch_b, operator_id)


@pytest.fixture
def client(db: Db) -> Iterator[TestClient]:
    config = ConsoleConfig(make_conninfo(db.url, user="app_api"), "p" * 40)
    with TestClient(create_app(config, PgPorts()), base_url="https://testserver") as test_client:
        response = test_client.post(
            "/api/login", json={"email": "op@a.test", "password": PASSWORD}
        )
        assert response.status_code == 200
        yield test_client


def test_call_list_reads_status_and_caller(db: Db) -> None:
    call_id = db.call(db.tenant_a, db.branch_1, status="transferred")
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        calls = PgPorts().list_calls(conn, location_ids=None, limit=10, before=None)
    assert [c.id for c in calls] == [call_id]
    assert calls[0].caller == "+79991112233"
    assert calls[0].outcome == "transferred"
    assert calls[0].transfer_summary == "caller_request"
    assert calls[0].has_recording is False


def test_real_rls_hides_other_tenant(db: Db) -> None:
    foreign = db.call(db.tenant_b, db.branch_b, transcript=[{"role": "user", "text": "x"}])
    ports = PgPorts()
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        assert ports.get_call(conn, foreign) is None
        assert ports.get_transcript(conn, foreign) is None
        assert list(ports.list_calls(conn, location_ids=None, limit=10, before=None)) == []


def test_branch_filter_applies_to_calls(db: Db) -> None:
    mine = db.call(db.tenant_a, db.branch_1)
    db.call(db.tenant_a, db.branch_2)
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        calls = PgPorts().list_calls(conn, location_ids=[db.branch_1], limit=10, before=None)
        none = PgPorts().list_calls(conn, location_ids=[], limit=10, before=None)
    assert [c.id for c in calls] == [mine]
    assert list(none) == []


def test_transcript_turns_use_voice_runtime_format(db: Db) -> None:
    turns = [{"role": "user", "text": "Алло"}, {"role": "assistant", "text": "Здравствуйте"}]
    call_id = db.call(db.tenant_a, db.branch_1, transcript=turns)
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        read = PgPorts().get_transcript(conn, call_id)
    assert read is not None
    assert [(t.speaker, t.text) for t in read] == [("user", "Алло"), ("assistant", "Здравствуйте")]


def test_missing_transcript_is_none(db: Db) -> None:
    call_id = db.call(db.tenant_a, db.branch_1)
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        assert PgPorts().get_transcript(conn, call_id) is None


@pytest.mark.parametrize(
    ("request_status", "booking_status", "reconciliation", "books"),
    [
        ("open", None, "none", True),
        ("open", "failed", "none", True),
        ("open", "rejected", "none", True),
        ("open", "not_found", "not_found", True),
        ("open", "unresolved", "unresolved", True),
        ("awaiting_reconcile", "unknown", "unknown", False),
        ("open", "unknown", "unknown", False),
        ("open", "pending", "unknown", False),
        ("open", "confirmed", "confirmed", False),
    ],
)
def test_reconciliation_mapping_and_atomic_gate(
    db: Db, request_status: str, booking_status: str | None, reconciliation: str, books: bool
) -> None:
    call_id = db.call(db.tenant_a, db.branch_1)
    request_id = db.booking_request(call_id, status=request_status, booking_status=booking_status)
    ports = PgPorts()
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        record = ports.get_request(conn, request_id)
        assert record is not None
        assert record.reconciliation == reconciliation
        assert record.location_id == db.branch_1
        assert record.contact == "+79994445566"
        outcome = ports.book_manually(
            conn, request_id=request_id, allowed_reconciliation=MANUAL_BOOKING_ALLOWED
        )
        after = ports.get_request(conn, request_id)
    assert outcome is (ManualBooking.DONE if books else ManualBooking.BLOCKED)
    assert after is not None
    assert after.status == ("done" if books else "open")


def test_callback_request_is_listed_and_closed(db: Db) -> None:
    call_id = db.call(db.tenant_a, db.branch_1)
    with psycopg.connect(db.url) as admin:
        request_id = _one(
            admin,
            "INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, reason)"
            " VALUES (%s, %s, %s, %s, 'callback', 'after_hours') RETURNING id",
            (db.tenant_a, db.branch_1, call_id, NOW),
        )
    ports = PgPorts()
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        found = ports.list_requests(conn, location_ids=[db.branch_1], status="open", limit=10)
        assert [(r.id, r.contact, r.topic, r.reason) for r in found] == [
            (request_id, "+79991112233", "callback", "after_hours")
        ]
        outcome = ports.book_manually(
            conn, request_id=request_id, allowed_reconciliation=MANUAL_BOOKING_ALLOWED
        )
        assert outcome is ManualBooking.DONE
        assert list(ports.list_requests(conn, location_ids=None, status="open", limit=10)) == []


def test_unknown_request_id_is_not_found(db: Db) -> None:
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        outcome = PgPorts().book_manually(
            conn, request_id=uuid4(), allowed_reconciliation=MANUAL_BOOKING_ALLOWED
        )
    assert outcome is ManualBooking.NOT_FOUND


def test_transfer_target_rules_on_voice_settings(db: Db) -> None:
    ports = PgPorts()
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        same = ports.set_transfer_target(conn, db.branch_1, FORWARDED)
        missing = ports.set_transfer_target(conn, db.branch_2, "+79990000003")
        saved = ports.set_transfer_target(conn, db.branch_1, "+79990000003")
        current = ports.get_transfer_target(conn, db.branch_1)
    assert same is TransferTargetUpdate.SAME_AS_FORWARDED
    assert missing is TransferTargetUpdate.NOT_PROVISIONED
    assert saved is TransferTargetUpdate.SAVED
    assert current == "+79990000003"


def test_pack_fields_merge_and_keep_other_settings(db: Db) -> None:
    manifest = load_pack(PACK_DIR).model_copy(
        update={
            "customizable": {
                "salon_name": Customizable(type="string"),
                "max_slots": Customizable(type="integer"),
            }
        }
    )
    with psycopg.connect(db.url) as admin:
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, %s, %s, 'passed')",
            (
                manifest.id,
                manifest.version,
                Jsonb(manifest.model_dump(mode="json")),
                manifest_digest(manifest),
            ),
        )
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version, settings) "
            "VALUES (%s, %s, %s, %s)",
            (db.tenant_a, manifest.id, manifest.version, Jsonb({"max_slots": 3})),
        )
    ports = PgPorts()
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        assert [f.key for f in ports.pack_fields(conn, db.branch_1)] == ["salon_name"]
        ports.set_pack_fields(conn, db.branch_1, {"salon_name": "Синтетика"})
        assert ports.pack_fields(conn, db.branch_1)[0].value == "Синтетика"
    with psycopg.connect(db.url) as admin:
        row = admin.execute("SELECT settings FROM tenant_pack_config").fetchone()
    assert row == ({"max_slots": 3, "salon_name": "Синтетика"},)


def test_no_pack_means_no_fields(db: Db) -> None:
    with db.api() as conn, tenant_transaction(conn, db.tenant_a):
        assert list(PgPorts().pack_fields(conn, db.branch_1)) == []


# End to end through the API on real tables


def test_transcript_view_is_journaled_end_to_end(db: Db, client: TestClient) -> None:
    call_id = db.call(
        db.tenant_a, db.branch_1, transcript=[{"role": "user", "text": "синтетика-фраза"}]
    )
    refused = client.post(f"/api/calls/{call_id}/transcript", json={})
    assert refused.status_code == 400
    response = client.post(f"/api/calls/{call_id}/transcript", json={"reason": "жалоба"})
    assert response.status_code == 200
    assert response.json() == {"turns": [{"speaker": "user", "text": "синтетика-фраза"}]}
    with psycopg.connect(db.url) as admin:
        rows = admin.execute("SELECT user_id, action, call_id, reason FROM audit_log").fetchall()
    assert rows == [(db.operator_id, "call.transcript.view", call_id, "жалоба")]


def test_operator_is_kept_to_own_branch_end_to_end(db: Db, client: TestClient) -> None:
    mine = db.call(db.tenant_a, db.branch_1)
    other = db.call(db.tenant_a, db.branch_2)
    items = client.get("/api/calls").json()["items"]
    assert [item["id"] for item in items] == [str(mine)]
    assert items[0]["caller"] == "•••2233"
    assert client.get(f"/api/calls/{other}").status_code == 404
    assert client.get(f"/api/calls?location_id={db.branch_2}").status_code == 403


def test_unknown_outcome_blocks_manual_booking_end_to_end(db: Db, client: TestClient) -> None:
    call_id = db.call(db.tenant_a, db.branch_1)
    request_id = db.booking_request(call_id, status="awaiting_reconcile", booking_status="unknown")
    item = client.get("/api/requests?status=open").json()["items"][0]
    assert item["manual_booking_blocked"] == "reconciliation_unknown"
    response = client.post(f"/api/requests/{request_id}/manual-booking")
    assert response.status_code == 409
    with psycopg.connect(db.url) as admin:
        row = admin.execute(
            "SELECT status FROM booking_requests WHERE id = %s", (request_id,)
        ).fetchone()
    assert row == ("awaiting_reconcile",)
