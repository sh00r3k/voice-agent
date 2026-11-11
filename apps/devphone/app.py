"""Browser phone: python -m apps.devphone.app  (ADR-0009, development only)

Plays the telephony provider: signs call.started / call.ended to the API exactly as a provider
would, and hands the browser the media URL and token the API answered with. The browser then
speaks the media protocol to the voice worker itself.

Env: APP_ENV=development, API_URL, TELEPHONY_WEBHOOK_SECRET, DEVPHONE_PORT (8090),
DEVPHONE_NUMBER (the demo tenant's number), DEVPHONE_CALLER (a synthetic caller number).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from apps.api.app import SIGNATURE_HEADER
from core.security.allowlist import UNRESTRICTED_ENVIRONMENTS

WEB = Path(__file__).parent / "web"


class HangupBody(BaseModel):
    call_id: str = Field(min_length=1, max_length=200)
    demo: str = "clinic"


class CallBody(BaseModel):
    demo: str = "clinic"


def sign(secret: bytes, body: bytes) -> str:
    return hmac.new(secret, body, hashlib.sha256).hexdigest()


def create_devphone_app(
    *,
    api_url: str,
    secret: bytes,
    number: str,
    caller: str,
    transport: httpx.AsyncBaseTransport | None = None,
    numbers: dict[str, str] | None = None,
    voice_url: str | None = None,
) -> FastAPI:
    """``numbers`` maps a demo to the tenant number it calls; ``voice_url`` turns on the media
    proxy, so a browser reaches the voice worker through this one port."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    demos = numbers or {"clinic": number}

    def number_for(demo: str) -> str:
        return demos.get(demo, number)

    async def post(event: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(event).encode()
        try:
            async with httpx.AsyncClient(timeout=10, transport=transport) as client:
                response = await client.post(
                    api_url.rstrip("/") + "/webhooks/telephony",
                    content=body,
                    headers={
                        SIGNATURE_HEADER: sign(secret, body),
                        "content-type": "application/json",
                    },
                )
        except httpx.HTTPError as error:
            raise HTTPException(502, f"api_unreachable: {type(error).__name__}") from None
        if response.status_code != 200:
            raise HTTPException(502, f"api_status_{response.status_code}")
        answer: dict[str, Any] = response.json()
        return answer

    @app.post("/api/call")
    async def call(body: CallBody | None = None) -> dict[str, Any]:
        demo = body.demo if body is not None else "clinic"
        provider_call = f"dev-{uuid.uuid4().hex[:12]}"
        answer = await post(
            {
                "event": "call.started",
                "event_id": f"ev-{uuid.uuid4().hex}",
                "call_id": provider_call,
                "to": number_for(demo),
                "from": caller,
                "started_at": datetime.now(UTC).isoformat(),
            }
        )
        if voice_url is not None and answer.get("action") == "connect":
            answer = {**answer, "url": "/media"}  # same origin: the proxy below
        return {**answer, "provider_call_id": provider_call}

    @app.post("/api/hangup")
    async def hangup(body: HangupBody) -> dict[str, Any]:
        return await post(
            {
                "event": "call.ended",
                "event_id": f"ev-{uuid.uuid4().hex}",
                "call_id": body.call_id,
                "to": number_for(body.demo),
            }
        )

    if voice_url is not None:

        @app.websocket("/media")
        async def media(browser: WebSocket) -> None:
            await browser.accept()
            token = browser.query_params.get("token", "")
            target = f"{voice_url.rstrip('/')}/media?token={token}"
            try:
                async with connect(target, max_size=2**22) as worker:

                    async def up() -> None:
                        while True:
                            message = await browser.receive()
                            if message.get("type") == "websocket.disconnect":
                                return
                            data = message.get("text") or message.get("bytes")
                            if data is not None:
                                await worker.send(data)

                    async def down() -> None:
                        async for data in worker:
                            if isinstance(data, bytes):
                                await browser.send_bytes(data)
                            else:
                                await browser.send_text(data)

                    tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
                    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in pending:
                        task.cancel()
            except (OSError, WebSocketException, WebSocketDisconnect):
                pass
            with contextlib.suppress(RuntimeError):
                await browser.close()

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def main() -> None:
    if os.environ.get("APP_ENV") not in UNRESTRICTED_ENVIRONMENTS:
        sys.exit("the browser phone runs only with APP_ENV=development")
    app = create_devphone_app(
        api_url=os.environ.get("API_URL", "http://127.0.0.1:8000"),
        secret=os.environ["TELEPHONY_WEBHOOK_SECRET"].encode(),
        number=os.environ.get("DEVPHONE_NUMBER", "+79990000100"),
        caller=os.environ.get("DEVPHONE_CALLER", "+79990000150"),
        numbers={"clinic": "+79990000100"},
        voice_url=os.environ.get("DEVPHONE_VOICE_URL", "ws://127.0.0.1:8100"),
    )
    uvicorn.run(
        app, host="127.0.0.1", port=int(os.environ.get("DEVPHONE_PORT", "8090")), log_level="info"
    )


if __name__ == "__main__":
    main()
