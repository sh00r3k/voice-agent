"""Local stand wiring (ADR-0009): provider choice, the browser phone, the demo schedule."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from apps.devphone.app import create_devphone_app
from apps.devphone.demo import SERVICES, adapters, demo_slots
from apps.voice.__main__ import resolve_providers
from core.packs.schema import ToolSpec
from core.providers.http_speech import ModelServerSTT, ModelServerTTS
from core.providers.openai_llm import OpenAICompatibleLLM

LOCAL = {
    "VOICE_PROVIDERS": "local",
    "MODEL_GPU_TOKEN": "t",
    "LLM_API_KEY": "k",
    "MODEL_GPU_URL": "http://gpu.local:8300",
}


def test_local_providers_run_only_outside_production() -> None:
    tools = [ToolSpec(name="list_services", description="Прайс")]
    providers = resolve_providers({**LOCAL, "APP_ENV": "development"}, tools)
    assert isinstance(providers.llm, OpenAICompatibleLLM)
    assert isinstance(providers.tts, ModelServerTTS)
    assert isinstance(providers.stt[0], ModelServerSTT)
    for env in ("production", "stage", ""):
        with pytest.raises(SystemExit):
            resolve_providers({**LOCAL, "APP_ENV": env}, tools)


def test_unknown_provider_mode_is_refused() -> None:
    with pytest.raises(SystemExit):
        resolve_providers({"APP_ENV": "development", "VOICE_PROVIDERS": "real"})


def test_phone_signs_call_started_like_a_provider_and_passes_the_answer() -> None:
    seen: list[dict[str, object]] = []

    def api(request: httpx.Request) -> httpx.Response:
        expected = hmac.new(b"secret", request.content, hashlib.sha256).hexdigest()
        assert request.headers["x-telephony-signature"] == expected
        seen.append(json.loads(request.content))
        if seen[-1]["event"] == "call.started":
            return httpx.Response(
                200, json={"action": "connect", "url": "ws://w/media", "token": "x"}
            )
        return httpx.Response(200, json={"action": "ack"})

    app = create_devphone_app(
        api_url="http://api.local",
        secret=b"secret",
        number="+79990000100",
        caller="+79990000150",
        transport=httpx.MockTransport(api),
    )
    client = TestClient(app)

    answer = client.post("/api/call").json()
    assert answer["action"] == "connect" and answer["token"] == "x"
    started = seen[0]
    assert started["to"] == "+79990000100" and started["from"] == "+79990000150"
    assert client.post("/api/hangup", json={"call_id": answer["provider_call_id"]}).json() == {
        "action": "ack"
    }
    assert seen[1]["event"] == "call.ended" and seen[1]["call_id"] == started["call_id"]
    assert client.get("/").status_code == 200


def test_phone_reports_an_unreachable_api() -> None:
    def down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    app = create_devphone_app(
        api_url="http://api.local",
        secret=b"s",
        number="+79990000100",
        caller="+79990000150",
        transport=httpx.MockTransport(down),
    )
    assert TestClient(app).post("/api/call").status_code == 502


def test_demo_schedule_is_deterministic_and_the_factory_serves_only_the_fake() -> None:
    day = date(2030, 3, 4)  # a Monday
    assert demo_slots(day) == demo_slots(day)
    assert {s.service_id for s in demo_slots(day)} == {s.service_id for s in SERVICES}
    factory = adapters({})
    adapter = factory(None, None, "fake")  # type: ignore[arg-type]
    assert adapter is not None and adapter.list_services() == list(SERVICES)
    assert factory(None, None, "medods") is None  # type: ignore[arg-type]

