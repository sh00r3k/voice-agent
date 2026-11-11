"""API process: python -m apps.api

Requires APP_ENV, DATABASE_URL_API (role app_api), REDIS_URL, TELEPHONY_WEBHOOK_SECRET,
MEDIA_TOKEN_SECRET and MEDIA_URL_TEMPLATE, for example ``wss://{worker}/media``.
"""

from __future__ import annotations

import os
from typing import Any

import redis.asyncio as aioredis
import uvicorn
from psycopg_pool import ConnectionPool

from apps.api.app import ApiRuntime, create_api_app
from apps.voice.state import WorkerRegistry
from core.security.allowlist import enforce_from_env
from core.security.logs import configure_logging


def main() -> None:
    configure_logging()
    enforce_from_env(os.environ)
    pool = ConnectionPool(os.environ["DATABASE_URL_API"], min_size=1, max_size=8, open=True)
    redis: Any = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    app = create_api_app(
        ApiRuntime(
            secret=os.environ["TELEPHONY_WEBHOOK_SECRET"].encode(),
            token_secret=os.environ["MEDIA_TOKEN_SECRET"].encode(),
            pool=pool,
            registry=WorkerRegistry(redis),
            media_url=os.environ["MEDIA_URL_TEMPLATE"],
        )
    )
    uvicorn.run(
        app,
        host=os.environ.get("API_BIND_HOST", "0.0.0.0"),  # noqa: S104 - container listener
        port=int(os.environ.get("API_PORT", "8000")),
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
