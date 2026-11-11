"""Owner report: aggregates only, so it can never expose a call's content."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg

from core.qa.rubric import ERROR_CODES

_REASON_TITLES = {
    "score_low": "Низкая оценка",
    "score_below_auto_pass": "Оценка ниже порога",
    "critic_disagrees": "Критик не согласен",
    "qa_failed": "Оценка не выполнена",
    "downgrade_refused": "Отказ снизить тревогу",
}


@dataclass(frozen=True)
class OwnerReport:
    calls: int
    booked: int
    transferred: int
    urgent: int
    manual: int
    failed: int
    avg_score: float | None
    reasons: list[tuple[str, int]]


def build_report(conn: psycopg.Connection, start: datetime, end: datetime) -> OwnerReport:
    """Aggregate calls in ``[start, end)``. Run inside the tenant's transaction."""
    row = conn.execute(
        """
        SELECT count(*),
               count(*) FILTER (WHERE booked),
               count(*) FILTER (WHERE transferred),
               count(*) FILTER (WHERE queue = 'urgent'),
               count(*) FILTER (WHERE queue = 'human_review'),
               count(*) FILTER (WHERE status = 'failed'),
               avg(score_pct)
        FROM qa_results WHERE started_at >= %s AND started_at < %s
        """,
        (start, end),
    ).fetchone()
    assert row is not None
    reasons = conn.execute(
        """
        SELECT code, count(*)
        FROM qa_results, LATERAL unnest(reason_codes) AS code
        WHERE started_at >= %s AND started_at < %s
        GROUP BY code ORDER BY count(*) DESC, code
        """,
        (start, end),
    ).fetchall()
    return OwnerReport(
        calls=row[0],
        booked=row[1],
        transferred=row[2],
        urgent=row[3],
        manual=row[4],
        failed=row[5],
        avg_score=None if row[6] is None else float(row[6]),
        reasons=[(str(code), int(count)) for code, count in reasons],
    )


def _reason_title(code: str) -> str:
    if code in ERROR_CODES:
        return ERROR_CODES[code][1]
    return _REASON_TITLES.get(code, code)


def render_report(report: OwnerReport) -> str:
    score = "нет данных" if report.avg_score is None else f"{report.avg_score:.0f}%"
    lines = [
        f"Звонков: {report.calls}",
        f"Записей: {report.booked}",
        f"Переводов на человека: {report.transferred}",
        f"Срочная очередь: {report.urgent}",
        f"Ручная проверка: {report.manual}",
        f"Оценка не выполнена: {report.failed}",
        f"Средняя оценка: {score}",
    ]
    if report.reasons:
        lines.append("Причины:")
        lines += [f"- {_reason_title(code)}: {count}" for code, count in report.reasons]
    return "\n".join(lines)
