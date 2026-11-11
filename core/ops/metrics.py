"""Operational metrics in the Prometheus text format. Aggregates only, no call data.

The main queue signal is the age of the oldest ready job, not the queue length (design M7).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import psycopg

_QUEUE_SQL = """
SELECT count(*), COALESCE(EXTRACT(EPOCH FROM now() - min(run_at)), 0)::float8
FROM jobs WHERE status = 'ready' AND run_at <= now()
"""
_XMIN_SQL = """
SELECT COALESCE(max(age(backend_xmin)), 0)::bigint,
       COALESCE(EXTRACT(EPOCH FROM max(now() - xact_start)), 0)::float8
FROM pg_stat_activity
WHERE backend_xmin IS NOT NULL AND pid <> pg_backend_pid()
"""
# Only a bare metric sample may pass through from a textfile: never labels or free text.
_TEXTFILE_LINE = re.compile(r"^[a-z_][a-z0-9_]* -?[0-9.]+(e[+-]?[0-9]+)?$")


@dataclass(frozen=True)
class DbStats:
    ready_jobs: int
    oldest_ready_age_seconds: float
    oldest_xmin_age: int
    longest_transaction_seconds: float


def collect(conn: psycopg.Connection) -> DbStats:
    queue = conn.execute(_QUEUE_SQL).fetchone()
    xmin = conn.execute(_XMIN_SQL).fetchone()
    if queue is None or xmin is None:
        raise RuntimeError("aggregate query returned no row")
    return DbStats(int(queue[0]), float(queue[1]), int(xmin[0]), float(xmin[1]))


def read_textfiles(directory: Path) -> list[str]:
    """Return valid samples written by backup, restore and partition jobs."""
    lines: list[str] = []
    for path in sorted(directory.glob("*.prom")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if _TEXTFILE_LINE.fullmatch(line):
                lines.append(line)
    return lines


def render(stats: DbStats | None, textfile_lines: list[str]) -> str:
    samples = [f"ops_exporter_db_up {0 if stats is None else 1}"]
    if stats is not None:
        samples += [
            f"jobs_ready_count {stats.ready_jobs}",
            f"jobs_oldest_ready_age_seconds {stats.oldest_ready_age_seconds}",
            f"db_oldest_xmin_age_transactions {stats.oldest_xmin_age}",
            f"db_longest_transaction_seconds {stats.longest_transaction_seconds}",
        ]
    return "\n".join([*samples, *textfile_lines]) + "\n"
