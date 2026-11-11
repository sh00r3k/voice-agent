from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.jobs import queue, worker
from core.qa.fakes import FakeQAModel
from core.qa.job import make_handler
from core.qa.report import build_report
from core.qa.rubric import LLM_CHECKS, STAGE_MAX
from core.qa.schemas import (
    AgentClaim,
    CallForQA,
    CallSummary,
    ClaimsAndJudgments,
    CriticReview,
    Fact,
    LLMJudgment,
    Scorecard,
    StageScore,
    Turn,
)
from core.qa.store import QA_KIND, delete_expired_results, enqueue_qa

pytestmark = pytest.mark.integration

STARTED = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def jobs_conn(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
        yield conn


def tenant(db: str, name: str = "t") -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,)
        ).fetchone()
        assert row is not None
        return UUID(str(row[0]))


class Source:
    def __init__(self, call: CallForQA | None) -> None:
        self.call = call

    def load(self, conn: psycopg.Connection, call_id: UUID) -> tuple[CallForQA, datetime] | None:
        return None if self.call is None else (self.call, STARTED)


def make_call(call_id: UUID) -> CallForQA:
    return CallForQA(
        call_id=call_id,
        synthetic=True,
        booking_confirmed=True,
        turns=[
            Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
            Turn(index=1, speaker="agent", text="Стоит 2500 рублей."),
        ],
        facts=[Fact(field="price", value="2500 ₽")],
    )


def fake(price: str = "2500") -> FakeQAModel:
    stages = [
        StageScore(stage=name, score=m, max_score=m, rationale="r")  # type: ignore[arg-type]
        for name, m in STAGE_MAX.items()
    ]
    claim = AgentClaim(turn_index=1, quote=price, field="price", value=price)
    return FakeQAModel(
        {
            "summary": CallSummary(
                intent="information",
                resolution="resolved",
                callback_needed=False,
                sentiment="neutral",
            ),
            "score": Scorecard(stages=stages, overall_comment="ok"),
            "claims": ClaimsAndJudgments(
                claims=[claim],
                judgments=[LLMJudgment(check_id=c[0], passed=True) for c in LLM_CHECKS],
            ),
            "critic": CriticReview(verdict="agree", comment="ok"),
        }
    )


def enqueue(db: str, tenant_id: UUID, call_id: UUID) -> None:
    with (
        psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn,
        tenant_transaction(conn, tenant_id),
    ):
        enqueue_qa(conn, tenant_id, call_id)


def run(db: str, conn: psycopg.Connection, source: Source, model: FakeQAModel) -> None:
    worker.run_once(conn, db, "w", {QA_KIND: make_handler(source, model)})


def row(db: str, call_id: UUID) -> tuple[str, str, list[str], float | None]:
    with psycopg.connect(db) as admin:
        found = admin.execute(
            "SELECT status, queue, reason_codes, score_pct FROM qa_results WHERE call_id = %s",
            (call_id,),
        ).fetchone()
        assert found is not None
        return found[0], found[1], found[2], None if found[3] is None else float(found[3])


def test_job_scores_and_saves(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake())
    assert row(db, call_id)[:2] == ("scored", "auto_pass")


def test_wrong_fact_goes_urgent_in_db(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake("999"))
    status, queue_name, codes, _ = row(db, call_id)
    assert (status, queue_name) == ("scored", "urgent")
    assert "ACC-01" in codes


def test_rerun_cannot_downgrade(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake("999"))
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake())
    _, queue_name, codes, _ = row(db, call_id)
    assert queue_name == "urgent"
    assert "downgrade_refused" in codes


def test_exhausted_job_goes_to_manual_review(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET max_attempts = 1")
    run(db, jobs_conn, Source(make_call(call_id)), FakeQAModel({"summary": RuntimeError("x")}))
    status, queue_name, codes, _ = row(db, call_id)
    assert (status, queue_name) == ("failed", "human_review")
    assert "qa_failed" in codes


def test_reaped_job_goes_to_manual_review(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET max_attempts = 1")
    assert queue.claim(jobs_conn, "w", 1, lease_seconds=60)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET locked_until = now() - interval '1 minute'")
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        assert queue.reap(reaper) == (0, 1)
    assert row(db, call_id)[1] == "human_review"


def test_failure_after_urgent_keeps_urgent(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake("999"))
    enqueue(db, tenant_id, call_id)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET max_attempts = 1 WHERE status = 'ready'")
    run(db, jobs_conn, Source(make_call(call_id)), FakeQAModel({"summary": RuntimeError("x")}))
    _, queue_name, codes, _ = row(db, call_id)
    assert queue_name == "urgent"
    assert "qa_failed" in codes


def test_missing_call_dies_permanently_to_manual(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, call_id = tenant(db), uuid4()
    enqueue(db, tenant_id, call_id)
    run(db, jobs_conn, Source(None), fake())
    assert row(db, call_id)[1] == "human_review"


def test_rls_isolates_results(db: str, jobs_conn: psycopg.Connection) -> None:
    first, second, call_id = tenant(db, "a"), tenant(db, "b"), uuid4()
    enqueue(db, first, call_id)
    run(db, jobs_conn, Source(make_call(call_id)), fake())
    assert jobs_conn.execute("SELECT count(*) FROM qa_results").fetchone() == (0,)
    with tenant_transaction(jobs_conn, second):
        assert jobs_conn.execute("SELECT count(*) FROM qa_results").fetchone() == (0,)
    with tenant_transaction(jobs_conn, first):
        assert jobs_conn.execute("SELECT count(*) FROM qa_results").fetchone() == (1,)


def test_cross_tenant_insert_refused(db: str, jobs_conn: psycopg.Connection) -> None:
    first, second = tenant(db, "a"), tenant(db, "b")
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(jobs_conn, first):
        jobs_conn.execute(
            "INSERT INTO qa_results (tenant_id, call_id, status, queue) "
            "VALUES (%s, %s, 'scored', 'urgent')",
            (second, uuid4()),
        )


def test_report_and_retention(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id, good, bad = tenant(db), uuid4(), uuid4()
    enqueue(db, tenant_id, good)
    run(db, jobs_conn, Source(make_call(good)), fake())
    enqueue(db, tenant_id, bad)
    run(db, jobs_conn, Source(make_call(bad)), fake("999"))
    start, end = STARTED - timedelta(days=1), STARTED + timedelta(days=1)
    with tenant_transaction(jobs_conn, tenant_id):
        report = build_report(jobs_conn, start, end)
    assert (report.calls, report.booked, report.urgent) == (2, 2, 1)
    assert ("ACC-01", 1) in report.reasons
    with tenant_transaction(jobs_conn, tenant_id):
        deleted = delete_expired_results(jobs_conn, STARTED + timedelta(days=30))
    assert set(deleted) == {good, bad}


def test_rls_is_forced_and_table_owned_by_app_owner(db: str) -> None:
    with psycopg.connect(db) as admin:
        found = admin.execute(
            "SELECT c.relrowsecurity, c.relforcerowsecurity, r.rolname FROM pg_class c "
            "JOIN pg_roles r ON r.oid = c.relowner WHERE c.relname = 'qa_results'"
        ).fetchone()
    assert found == (True, True, "app_owner")
