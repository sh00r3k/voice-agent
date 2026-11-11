"""The one sanctioned way to put a tenant on a pack version (WR-4).

    python -m apps.admin.activate activate --tenant <uuid> --pack <id> --version <v>
    python -m apps.admin.activate rollback --tenant <uuid> --pack <id>

Connects as app_admin through DATABASE_URL_ADMIN: no other application role may write the
active version. Open legal blockers refuse the change before anything is written.

Exit codes: 0 done, 1 database or registry unavailable, 2 bad arguments,
3 blocked by legal gates, 4 refused (unknown tenant, no passed regression, nothing to roll
back to).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO
from uuid import UUID

import psycopg

from core.db.tenant import tenant_transaction
from core.ops.legal_gates import REGISTRY_PATH, ActionBlocked, LegalGatesUnavailable
from core.packs.repository import ActivationRefused, NoPreviousVersion, activate, rollback
from core.security.logs import configure_logging

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_UNAVAILABLE = 1
EXIT_USAGE = 2
EXIT_BLOCKED = 3
EXIT_REFUSED = 4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m apps.admin.activate")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("activate", "rollback"):
        command = commands.add_parser(name)
        command.add_argument("--tenant", type=UUID, required=True)
        command.add_argument("--pack", required=True)
        if name == "activate":
            command.add_argument("--version", required=True)
    return parser


def run(
    argv: Sequence[str],
    env: Mapping[str, str],
    *,
    gates: Path = REGISTRY_PATH,
    out: TextIO | None = None,
) -> int:
    """Parse, act and return an exit code. ``gates`` is a parameter for tests, not a flag."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as error:
        return EXIT_USAGE if error.code else EXIT_OK
    url = env.get("DATABASE_URL_ADMIN")
    if not url:
        print("DATABASE_URL_ADMIN is not set", file=sys.stderr)
        return EXIT_USAGE
    tenant: UUID = args.tenant
    try:
        with psycopg.connect(url, autocommit=True) as conn, tenant_transaction(conn, tenant):
            if conn.execute("SELECT 1 FROM tenants WHERE id = %s", (tenant,)).fetchone() is None:
                print(f"tenant {tenant} not found", file=sys.stderr)
                return EXIT_REFUSED
            if args.command == "activate":
                activate(conn, tenant, args.pack, args.version, gates=gates)
                result = args.version
            else:
                result = rollback(conn, tenant, args.pack, gates=gates)
    except ActionBlocked as error:
        print(f"blocked by open legal gates: {', '.join(error.gate_ids)}", file=sys.stderr)
        logger.warning(
            "admin.activation_blocked",
            extra={"tenant_id": str(tenant), "error_code": "legal_gates.open"},
        )
        return EXIT_BLOCKED
    except (ActivationRefused, NoPreviousVersion) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_REFUSED
    except (psycopg.Error, LegalGatesUnavailable) as error:
        print(f"unavailable: {type(error).__name__}", file=sys.stderr)
        logger.error("admin.activation_failed", extra={"error_code": type(error).__name__.lower()})
        return EXIT_UNAVAILABLE
    print(f"tenant {tenant}: {args.pack} {result}", file=out or sys.stdout)
    logger.info(f"admin.pack_{args.command}", extra={"tenant_id": str(tenant)})
    return EXIT_OK


def main() -> None:
    configure_logging()
    sys.exit(run(sys.argv[1:], os.environ))


if __name__ == "__main__":
    main()
