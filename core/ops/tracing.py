"""Call tracing through the safe log channel: a stage name, ``call_id`` and a duration (SR-1)."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from uuid import UUID

logger = logging.getLogger(__name__)


class Stage(StrEnum):
    STT = "stt"
    LLM = "llm"
    GUARDRAIL = "guardrail"
    TTS = "tts"
    TOOL = "tool"
    TRANSFER = "transfer"


@contextmanager
def span(stage: Stage, call_id: UUID) -> Iterator[None]:
    """Time one stage of a call. A failing stage is recorded by exception type only."""
    started = time.perf_counter()
    event = f"trace.{stage.value}"
    try:
        yield
    except BaseException as error:
        logger.warning(
            f"{event}.failed",
            extra={
                "call_id": call_id,
                "duration_ms": (time.perf_counter() - started) * 1000,
                "error_code": f"trace.{type(error).__name__.lower()}",
            },
        )
        raise
    logger.info(
        event,
        extra={"call_id": call_id, "duration_ms": (time.perf_counter() - started) * 1000},
    )
