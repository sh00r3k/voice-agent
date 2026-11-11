"""Fixtures for tests that need a real Postgres (scripts/dev/test-db.sh).

An unreachable server fails these tests instead of skipping them, so a broken database
cannot pass the commit and push gates silently.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from core.db.migrate import MIGRATIONS_DIR, migrate

ADMIN_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:55432/postgres")


def _template_name() -> str:
    """Named by the migration contents, so a changed migration builds a new template."""
    digest = hashlib.sha256()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return f"template_{digest.hexdigest()[:16]}"


@pytest.fixture(scope="session")
def migrated_template() -> str:
    """Migrate once per run; each test clones the result instead of re-running migrations."""
    name = _template_name()
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        # Serializes concurrent pytest processes building the same template.
        admin.execute("SELECT pg_advisory_lock(7203115)")
        try:
            exists = admin.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
            ).fetchone()
            if exists is None:
                building = f"{name}_building_{uuid.uuid4().hex[:8]}"
                admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(building)))
                migrate(make_conninfo(ADMIN_URL, dbname=building))
                admin.execute(
                    sql.SQL("ALTER DATABASE {} RENAME TO {}").format(
                        sql.Identifier(building), sql.Identifier(name)
                    )
                )
        finally:
            admin.execute("SELECT pg_advisory_unlock(7203115)")
    return name


def _temporary_database(template: str | None) -> Iterator[str]:
    name = f"test_{uuid.uuid4().hex}"
    create = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        create = sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
            sql.Identifier(name), sql.Identifier(template)
        )
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(create)
        if template is not None:
            # A clone does not inherit database-level grants, so re-apply what 0001 revoked.
            admin.execute(
                sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC").format(
                    sql.Identifier(name)
                )
            )
    try:
        yield make_conninfo(ADMIN_URL, dbname=name)
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def database_url(migrated_template: str) -> Iterator[str]:
    """A fresh database with every migration applied, dropped after the test.

    Calling migrate() on it again is a no-op, as on any up-to-date database.
    """
    yield from _temporary_database(migrated_template)


@pytest.fixture
def empty_database_url() -> Iterator[str]:
    """A fresh database with no migrations, for tests of the migration runner itself."""
    yield from _temporary_database(None)
