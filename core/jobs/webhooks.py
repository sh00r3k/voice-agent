"""Signed, idempotent intake of provider webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb


class InvalidSignature(ValueError):
    """The webhook signature does not match. The event must not be stored."""


def verify_signature(secret: bytes, body: bytes, signature: str) -> None:
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        raise InvalidSignature


def accept(
    conn: psycopg.Connection,
    *,
    secret: bytes,
    body: bytes,
    signature: str,
    provider: str,
    event_id: Callable[[dict[str, Any]], str],
    tenant_id: UUID | None = None,
) -> bool:
    """Verify an event and store exactly what was signed. Return False for a duplicate."""
    verify_signature(secret, body, signature)
    payload = json.loads(body)
    row = conn.execute(
        "SELECT inbox_put(%s, %s, %s, %s)",
        (provider, event_id(payload), Jsonb(payload), tenant_id),
    ).fetchone()
    return bool(row and row[0])
