"""Transaction-scoped tenant context for row level security."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

import psycopg
from psycopg.pq import TransactionStatus


class TenantContextError(RuntimeError):
    """A tenant block was opened inside a transaction of another context."""


@contextmanager
def tenant_transaction(conn: psycopg.Connection, tenant_id: UUID) -> Iterator[psycopg.Connection]:
    """Open a transaction in which RLS policies see only ``tenant_id``.

    The setting is local to the outermost transaction, so a pooled connection cannot carry
    it over. An inner block would outlive its savepoint, so nesting is allowed only for the
    tenant that is already set.
    """
    if conn.info.transaction_status != TransactionStatus.IDLE:
        row = conn.execute("SELECT current_setting('app.tenant_id', true)").fetchone()
        if row is None or row[0] != str(tenant_id):
            raise TenantContextError("nested tenant block needs the same tenant")
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))
        yield conn
