"""Run the console: ``python -m apps.console``. The database URL must use the app_api role."""

from __future__ import annotations

import os

import uvicorn

from apps.console.app import create_app
from apps.console.config import ConsoleConfig
from apps.console.pg_ports import PgPorts
from core.security.logs import configure_logging


def main() -> None:
    configure_logging()
    app = create_app(ConsoleConfig.from_env(), PgPorts())
    uvicorn.run(
        app,
        host=os.environ.get("CONSOLE_HOST", "127.0.0.1"),
        port=int(os.environ.get("CONSOLE_PORT", "8090")),
        access_log=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()
