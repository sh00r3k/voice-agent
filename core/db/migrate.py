"""Forward-only migration runner (constitution AR-4).

Applied migrations are immutable: a changed checksum, a deleted file, or a new file ordered
before the latest applied one stops the run before anything is executed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import LiteralString

import psycopg
from psycopg import sql

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_FILENAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
# Arbitrary constant: serializes concurrent runners on one database.
_LOCK_ID = 7_203_114_501

_CREATE_LEDGER: LiteralString = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version    text PRIMARY KEY,
  checksum   text NOT NULL,
  applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    """The migration set violates the forward-only contract."""


@dataclass(frozen=True)
class Migration:
    version: str
    path: Path
    body: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.body.encode()).hexdigest()


def load_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    migrations: list[Migration] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.sql")):
        match = _FILENAME.match(path.name)
        if match is None:
            raise MigrationError(f"bad migration filename: {path.name}")
        version = match.group(1)
        if version in seen:
            raise MigrationError(f"duplicate migration version: {version}")
        seen.add(version)
        migrations.append(Migration(version, path, path.read_text(encoding="utf-8")))
    return migrations


def check_contract(migrations: list[Migration], applied: dict[str, str]) -> list[Migration]:
    """Return pending migrations, or raise if applied history was altered."""
    on_disk = {m.version: m for m in migrations}
    for version, checksum in applied.items():
        migration = on_disk.get(version)
        if migration is None:
            raise MigrationError(f"applied migration is missing on disk: {version}")
        if migration.checksum != checksum:
            raise MigrationError(f"applied migration was modified: {migration.path.name}")

    pending = [m for m in migrations if m.version not in applied]
    if applied and pending and pending[0].version < max(applied):
        raise MigrationError(f"migration ordered before applied history: {pending[0].path.name}")
    return pending


def migrate(conninfo: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations, each in its own transaction. Return applied versions."""
    migrations = load_migrations(directory)
    done: list[str] = []
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_ID,))
        try:
            conn.execute(_CREATE_LEDGER)
            rows = conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
            for migration in check_contract(migrations, dict(rows)):
                with conn.transaction():
                    # The body is a trusted file from the repository, not external input.
                    conn.execute(sql.SQL(migration.body))
                    # A migration may SET LOCAL ROLE app_owner; the ledger belongs to the runner.
                    conn.execute("RESET ROLE")
                    conn.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                        (migration.version, migration.checksum),
                    )
                done.append(migration.version)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_ID,))
    return done
