"""Monthly partition maintenance for ``calls``: python -m core.ops.partitions

Requires DATABASE_URL_MIGRATE (a member of app_owner). OPS_TEXTFILE_DIR receives the
freshness metric.

A partition is dropped only when every tenant's retention has passed and it is already
empty: rows are removed by the per-tenant sweep, which journals each call (SR-5).
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import psycopg
from psycopg import sql

from core.security.logs import configure_logging

logger = logging.getLogger(__name__)

DEFAULT_MONTHS_AHEAD = 3
DEFAULT_GRACE_DAYS = 7
METRIC = "ops_partitions_last_success_timestamp_seconds"
_TABLE = re.compile(r"^[a-z_][a-z0-9_]*$")
_BOUND = re.compile(r"FOR VALUES FROM \('([^']+)'\) TO \('([^']+)'\)")


class PartitionError(RuntimeError):
    """The table cannot be maintained as a monthly range-partitioned table."""


@dataclass(frozen=True)
class PartitionReport:
    created: tuple[str, ...]
    dropped: tuple[str, ...]
    blocked: tuple[str, ...]


@dataclass(frozen=True)
class _Partition:
    name: str
    start: datetime
    end: datetime


def _month_start(moment: datetime, offset: int = 0) -> datetime:
    index = moment.year * 12 + moment.month - 1 + offset
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def _prepare(conn: psycopg.Connection) -> None:
    conn.execute("SET LOCAL ROLE app_owner")
    # Bounds are printed in the session zone, and months must be cut in one fixed zone.
    conn.execute("SET LOCAL TIME ZONE 'UTC'")
    conn.execute("SET LOCAL lock_timeout = '5s'")


def _partitions(conn: psycopg.Connection, table: str) -> list[_Partition]:
    if conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,):
        raise PartitionError("table_missing")
    rows = conn.execute(
        "SELECT c.relname, pg_get_expr(c.relpartbound, c.oid) FROM pg_inherits i "
        "JOIN pg_class c ON c.oid = i.inhrelid WHERE i.inhparent = to_regclass(%s)",
        (table,),
    ).fetchall()
    partitions = []
    for name, bound in rows:
        match = _BOUND.search(bound)
        if match:  # The default partition has no range.
            start, end = (datetime.fromisoformat(value) for value in match.groups())
            partitions.append(_Partition(name, start, end))
    return partitions


def ensure_partitions(
    conn: psycopg.Connection,
    now: datetime,
    table: str = "calls",
    months_ahead: int = DEFAULT_MONTHS_AHEAD,
) -> tuple[str, ...]:
    """Create the current month and ``months_ahead`` following ones. Safe to repeat."""
    if not _TABLE.fullmatch(table):
        raise PartitionError("bad_table_name")
    created: list[str] = []
    with conn.transaction():
        _prepare(conn)
        existing = _partitions(conn, table)
        for offset in range(months_ahead + 1):
            start = _month_start(now, offset)
            end = _month_start(now, offset + 1)
            if any(p.start < end and start < p.end for p in existing):
                continue
            name = f"{table}_{start:%Y_%m}"
            conn.execute(
                sql.SQL(
                    "CREATE TABLE {} PARTITION OF {} FOR VALUES FROM ({}) TO ({})"
                ).format(
                    sql.Identifier(name),
                    sql.Identifier(table),
                    sql.Literal(start.isoformat()),
                    sql.Literal(end.isoformat()),
                )
            )
            created.append(name)
    return tuple(created)


def drop_expired(
    conn: psycopg.Connection,
    now: datetime,
    table: str = "calls",
    grace_days: int = DEFAULT_GRACE_DAYS,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Drop empty partitions past the longest tenant retention. Return (dropped, blocked)."""
    if not _TABLE.fullmatch(table):
        raise PartitionError("bad_table_name")
    with conn.transaction():
        _prepare(conn)
        row = conn.execute("SELECT max(retention_days) FROM tenants").fetchone()
        if row is None or row[0] is None:
            return (), ()  # No tenants, so no retention to reason about.
        cutoff = now - timedelta(days=int(row[0]) + grace_days)
        expired = [p for p in _partitions(conn, table) if p.end <= cutoff]
    dropped: list[str] = []
    blocked: list[str] = []
    for partition in expired:
        identifier = sql.Identifier(partition.name)
        with conn.transaction():
            _prepare(conn)
            # Locked first: a row committed after the check would otherwise be lost.
            conn.execute(sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(identifier))
            query = sql.SQL("SELECT EXISTS (SELECT 1 FROM {})").format(identifier)
            has_rows = conn.execute(query).fetchone()
            if cast(tuple[bool], has_rows)[0]:
                blocked.append(partition.name)
                continue
            conn.execute(sql.SQL("DROP TABLE {}").format(identifier))
            dropped.append(partition.name)
    return tuple(dropped), tuple(blocked)


def maintain(conn: psycopg.Connection, now: datetime, table: str = "calls") -> PartitionReport:
    created = ensure_partitions(conn, now, table)
    dropped, blocked = drop_expired(conn, now, table)
    return PartitionReport(created, dropped, blocked)


def write_metric(directory: Path, timestamp: float) -> None:
    target = directory / "partitions.prom"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(f"{METRIC} {timestamp:.0f}\n", encoding="utf-8")
    temporary.replace(target)


def main() -> None:
    configure_logging()
    try:
        with psycopg.connect(os.environ["DATABASE_URL_MIGRATE"]) as conn:
            report = maintain(conn, datetime.now(UTC))
    except (psycopg.Error, PartitionError) as error:
        logger.error("ops.partitions.failed", extra={"error_code": type(error).__name__.lower()})
        sys.exit(1)
    logger.info("ops.partitions.created", extra={"count": len(report.created)})
    logger.info("ops.partitions.dropped", extra={"count": len(report.dropped)})
    logger.info("ops.partitions.blocked", extra={"count": len(report.blocked)})
    directory = os.environ.get("OPS_TEXTFILE_DIR")
    if directory:
        write_metric(Path(directory), time.time())


if __name__ == "__main__":
    main()
