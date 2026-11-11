"""The ``qa.score`` job handler.

An exhausted job needs no code here: a trigger on ``jobs`` puts the call in manual review on
every path to ``dead``, including the lease reaper (migration 0020).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Protocol
from uuid import UUID

import psycopg

from core.jobs.queue import Job
from core.jobs.worker import Handler, PermanentJobError
from core.qa.llm import QAModel
from core.qa.pipeline import analyze
from core.qa.schemas import CallForQA
from core.qa.store import save_result

logger = logging.getLogger(__name__)


class CallSource(Protocol):
    """The seam to the call store. Returns None when the call does not exist."""

    def load(self, conn: psycopg.Connection, call_id: UUID) -> tuple[CallForQA, datetime] | None:
        """Return the finished call and its start time, read in the job's tenant context."""
        ...


def make_handler(source: CallSource, model: QAModel) -> Handler:
    def handle(conn: psycopg.Connection, job: Job) -> None:
        if job.tenant_id is None:
            raise PermanentJobError("qa.no_tenant")
        try:
            call_id = UUID(str(job.payload["call_id"]))
        except (KeyError, ValueError):
            raise PermanentJobError("qa.bad_payload") from None
        loaded = source.load(conn, call_id)
        if loaded is None:
            raise PermanentJobError("qa.call_not_found")
        call, started_at = loaded
        result = analyze(call, model)
        save_result(conn, job.tenant_id, result, started_at)
        logger.info(
            "qa.scored",
            extra={"call_id": str(call_id), "tenant_id": str(job.tenant_id)},
        )

    return handle
