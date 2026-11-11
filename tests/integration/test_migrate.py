from __future__ import annotations

from pathlib import Path

import psycopg
import pytest

from core.db.migrate import MigrationError, migrate

pytestmark = pytest.mark.integration


def write(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8")
    return path


def test_applies_in_order_and_is_idempotent(empty_database_url: str, tmp_path: Path) -> None:
    write(tmp_path, "0001_a.sql", "CREATE TABLE a (id int);")
    write(tmp_path, "0002_b.sql", "CREATE TABLE b (id int);")

    assert migrate(empty_database_url, tmp_path) == ["0001", "0002"]
    assert migrate(empty_database_url, tmp_path) == []


def test_modified_applied_migration_is_rejected(empty_database_url: str, tmp_path: Path) -> None:
    path = write(tmp_path, "0001_a.sql", "CREATE TABLE a (id int);")
    migrate(empty_database_url, tmp_path)
    path.write_text("CREATE TABLE a (id bigint);", encoding="utf-8")

    with pytest.raises(MigrationError, match="modified"):
        migrate(empty_database_url, tmp_path)


def test_deleted_applied_migration_is_rejected(empty_database_url: str, tmp_path: Path) -> None:
    path = write(tmp_path, "0001_a.sql", "CREATE TABLE a (id int);")
    migrate(empty_database_url, tmp_path)
    path.unlink()

    with pytest.raises(MigrationError, match="missing"):
        migrate(empty_database_url, tmp_path)


def test_migration_before_applied_history_is_rejected(
    empty_database_url: str, tmp_path: Path
) -> None:
    write(tmp_path, "0002_b.sql", "CREATE TABLE b (id int);")
    migrate(empty_database_url, tmp_path)
    write(tmp_path, "0001_a.sql", "CREATE TABLE a (id int);")

    with pytest.raises(MigrationError, match="before applied"):
        migrate(empty_database_url, tmp_path)


def test_failed_migration_rolls_back_entirely(empty_database_url: str, tmp_path: Path) -> None:
    write(tmp_path, "0001_bad.sql", "CREATE TABLE a (id int); SELECT 1 / 0;")

    with pytest.raises(psycopg.Error):
        migrate(empty_database_url, tmp_path)

    with psycopg.connect(empty_database_url) as conn:
        assert conn.execute("SELECT to_regclass('a')").fetchone() == (None,)
        assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone() == (0,)


def test_bad_filename_is_rejected(empty_database_url: str, tmp_path: Path) -> None:
    write(tmp_path, "add_table.sql", "SELECT 1;")

    with pytest.raises(MigrationError, match="filename"):
        migrate(empty_database_url, tmp_path)
