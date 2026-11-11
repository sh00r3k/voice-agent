import json

import pytest
from fastapi.testclient import TestClient

from conftest import CALLS_DIR


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("CALLQA_PROVIDER", "fake")
    from callqa import api

    api._pipeline.cache_clear()
    api._results.clear()
    monkeypatch.setattr(api, "OUT_DIR", tmp_path)
    return TestClient(api.app)


def _call(name):
    return json.loads((CALLS_DIR / f"{name}.json").read_text())


def test_health(client):
    assert client.get("/health").json()["provider"].startswith("fake")


def test_analyze_and_report(client):
    r = client.post("/calls/analyze", json={"call": _call("call-007-card-readback")})
    assert r.status_code == 200
    body = r.json()
    assert body["triage"]["queue"] == "urgent"
    assert any(f["id"] == "R-PII-CARD" for f in body["flags"])
    page = client.get("/report")
    assert page.status_code == 200 and "call-007-card-readback" in page.text


def test_inline_crm_record_overrides_mock(client):
    from callqa.config import MockCRM

    rec = MockCRM().get("AUT-5520-1187").model_dump()
    rec["coverages"][2]["deductible"] = 500  # caller's CRM says $500 -> no hallucination
    r = client.post(
        "/calls/analyze", json={"call": _call("call-003-wrong-deductible"), "crm_record": rec}
    )
    assert r.status_code == 200
    assert not [c for c in r.json()["fact_check"]["checked"] if c["verdict"] == "mismatch"]


def test_bad_payload_is_422(client):
    assert client.post("/calls/analyze", json={"call": {"call_id": "x"}}).status_code == 422


def test_guardrail_endpoint(client):
    history = [
        {"index": 0, "speaker": "customer", "start": 0, "end": 1, "text": "Am I covered for this?"}
    ]
    r = client.post(
        "/guardrail/check", json={"history": history, "draft": "Yes, you're definitely covered."}
    )
    assert r.json()["allow"] is False
    r = client.post(
        "/guardrail/check", json={"history": history, "draft": "An adjuster will confirm coverage."}
    )
    assert r.json()["allow"] is True


def test_guardrail_endpoint_crm_state_and_latency(client):
    body = {
        "draft": "Your collision deductible is $500.",
        "policy_number": "AUT-5520-1187",
        "state": {"identity_verified": True, "recording_disclosed": True, "ai_disclosed": True},
    }
    r = client.post("/guardrail/check", json=body).json()
    assert r["decision"] == "rewrite" and "$1,000" in r["reply"]
    assert r["reasons"][0]["rule_id"] == "G-FACT"
    for k in ("latency_ms_deterministic", "latency_ms_llm", "latency_ms_total"):
        assert r[k] >= 0
    assert r["latency_ms_deterministic"] < 50


def test_guardrail_endpoint_infers_state_and_blocks(client):
    history = [
        {"index": 0, "speaker": "agent", "start": 0, "end": 1,
         "text": "Hi, I'm Ava, a virtual assistant. This call is recorded."},
        {"index": 1, "speaker": "customer", "start": 1, "end": 2,
         "text": "Quiero hablar con una persona."},
    ]  # fmt: skip
    r = client.post(
        "/guardrail/check",
        json={"history": history, "draft": "Claro, yo le ayudo.", "policy_number": "AUT-4471-2290",
              "infer_state": True},
    ).json()  # fmt: skip
    assert r["decision"] == "block_and_transfer"
    assert r["handoff"]["language"] == "es" and r["handoff"]["policy_number"] is None
