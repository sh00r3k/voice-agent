from __future__ import annotations

import logging
import uuid
from pathlib import Path

import pytest

from core.ops.metrics import DbStats, read_textfiles, render
from core.ops.tracing import Stage, span
from core.security.logs import SafeJsonFormatter


def test_render_reports_db_down_without_stats() -> None:
    assert render(None, []) == "ops_exporter_db_up 0\n"


def test_render_includes_queue_age() -> None:
    text = render(DbStats(3, 130.5, 10, 2.0), [])
    assert "jobs_oldest_ready_age_seconds 130.5" in text and "ops_exporter_db_up 1" in text


def test_textfile_passes_only_bare_samples(tmp_path: Path) -> None:
    (tmp_path / "a.prom").write_text(
        'ops_backup_last_success_timestamp_seconds 1700000000\n'
        'evil{name="Иван Петров"} 1\n# comment +79991234567\nfree text\n'
    )
    assert read_textfiles(tmp_path) == ["ops_backup_last_success_timestamp_seconds 1700000000"]


def test_span_logs_only_stage_call_id_and_duration(caplog: pytest.LogCaptureFixture) -> None:
    call_id = uuid.uuid4()
    with caplog.at_level(logging.INFO), pytest.raises(ValueError), span(Stage.LLM, call_id):
        raise ValueError("Иван Петров +79991234567")
    line = SafeJsonFormatter().format(caplog.records[-1])
    assert "trace.llm.failed" in line and str(call_id) in line
    assert "Иван" not in line and "7999" not in line
