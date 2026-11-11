"""Alerts are error-level events with a fixed code, routed to a person by operations (M7)."""

from __future__ import annotations

import logging
from uuid import UUID

logger = logging.getLogger("voice.alert")


def raise_alert(code: str, call_id: UUID | str | None = None) -> None:
    """``code`` must be a constant from the code, never built from call data."""
    extra = {"call_id": str(call_id)} if call_id is not None else {}
    logger.error(code, extra=extra)
