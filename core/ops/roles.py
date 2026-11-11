"""Set database role passwords from the environment: python -m core.ops.roles

Migrations create login roles without passwords. Requires DATABASE_URL_MIGRATE.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping

import psycopg
from psycopg import sql

from core.security.logs import configure_logging

logger = logging.getLogger(__name__)

ROLE_ENV = {
    "app_api": "APP_API_DB_PASSWORD",
    "app_voice": "APP_VOICE_DB_PASSWORD",
    "app_jobs": "APP_JOBS_DB_PASSWORD",
    "app_reaper": "APP_REAPER_DB_PASSWORD",
    "app_monitor": "APP_MONITOR_DB_PASSWORD",
    "app_admin": "APP_ADMIN_DB_PASSWORD",
}


class RolePasswordMissing(RuntimeError):
    """A role has no password in the environment."""


def apply_passwords(conn: psycopg.Connection, env: Mapping[str, str]) -> None:
    for role, variable in ROLE_ENV.items():
        password = env.get(variable)
        if not password:
            raise RolePasswordMissing(variable)
        conn.execute(
            sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(password)
            )
        )


def main() -> None:
    configure_logging()
    try:
        with psycopg.connect(os.environ["DATABASE_URL_MIGRATE"]) as conn:
            apply_passwords(conn, os.environ)
    except (psycopg.Error, RolePasswordMissing) as error:
        logger.error("ops.roles.failed", extra={"error_code": type(error).__name__.lower()})
        sys.exit(1)


if __name__ == "__main__":
    main()
