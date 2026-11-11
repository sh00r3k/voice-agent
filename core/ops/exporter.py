"""Metrics endpoint: python -m core.ops.exporter

Requires DATABASE_URL_MONITOR (role app_monitor). OPS_TEXTFILE_DIR adds samples from batch
jobs, OPS_EXPORTER_PORT sets the port (default 9108).
"""

from __future__ import annotations

import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psycopg

from core.ops.metrics import DbStats, collect, read_textfiles, render
from core.security.logs import configure_logging

logger = logging.getLogger(__name__)
_CONNECT_TIMEOUT_SECONDS = 3


def scrape(conninfo: str, textfile_dir: Path | None) -> str:
    stats: DbStats | None = None
    try:
        with psycopg.connect(conninfo, connect_timeout=_CONNECT_TIMEOUT_SECONDS) as conn:
            stats = collect(conn)
    except psycopg.Error as error:
        logger.warning("ops.exporter.db_error", extra={"error_code": type(error).__name__.lower()})
    return render(stats, read_textfiles(textfile_dir) if textfile_dir else [])


def make_handler(conninfo: str, textfile_dir: Path | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - name is fixed by BaseHTTPRequestHandler
            if self.path != "/metrics":
                self.send_error(404)
                return
            body = scrape(conninfo, textfile_dir).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return  # Request lines must not reach the logs (SR-1).

    return Handler


def main() -> None:
    configure_logging()
    directory = os.environ.get("OPS_TEXTFILE_DIR")
    handler = make_handler(
        os.environ["DATABASE_URL_MONITOR"], Path(directory) if directory else None
    )
    port = int(os.environ.get("OPS_EXPORTER_PORT", "9108"))
    ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main()
