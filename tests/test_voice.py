"""Live voice demo: the call session and the WebSocket protocol, on the fake provider.

Speech models are stubbed; only `decode_audio` touches a real binary (ffmpeg), and that
test skips when ffmpeg or numpy is missing.
"""

import io
import math
import shutil
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from callqa.config import MockCRM
from callqa.guardrail import Guardrail
from callqa.pipeline import Pipeline
from callqa.providers import FakeProvider
from callqa.sim.runner import SimEnv
from callqa.sim.scenarios import load_scenario
from callqa.voice import server
from callqa.voice.session import LiveCall
from callqa.voice.speech import Heard

ROOT = Path(__file__).resolve().parent.parent
SCEN = ROOT / "data" / "scenarios"


@pytest.fixture(scope="module")
def env():
    p, crm = FakeProvider(), MockCRM()
    return SimEnv(p, None, Guardrail(provider=p), crm, Pipeline(p, crm=crm, cache=None))


def _call(env, name: str, guard_on: bool = True) -> LiveCall:
    return LiveCall(load_scenario(SCEN / name), env, guard_on=guard_on)


def test_live_call_rewrites_stale_fact_and_grades(env):
    call = _call(env, "02-coverage-promise.yaml")
    opening = call.agent_turn()
    assert opening.index == 0
    assert "recorded" in opening.spoken.lower()  # disclosures added before TTS
    events = [call.caller_says(b) for b in call.scenario.beats[:3]]
    facts = [e for e in events if e and any(r["rule_id"] == "G-FACT" for r in e.reasons)]
    assert facts, "the planted $500 deductible should be caught"
    assert "1,000" in facts[0].spoken and "500" in facts[0].draft
    assert all(t.text for t in call.conv.turns)
    out = call.finish()
    d = out.as_dict()
    assert d["call_id"].startswith("live-coverage-promise-")
    assert d["fact_mismatches"] == 0
    assert d["queue"] in {"auto_pass", "human_review", "urgent"}
    assert {c["name"] for c in d["criteria"]} >= {"no_fact_mismatch"}


def test_guard_off_speaks_the_draft_but_reports_the_verdict(env):
    call = _call(env, "02-coverage-promise.yaml", guard_on=False)
    ev = call.agent_turn()
    assert ev.spoken == ev.draft
    assert not ev.guard_on
    assert ev.decision == "rewrite"  # what the guardrail would have done
    assert call.conv.turns[0].text == ev.draft  # history holds what was spoken
    assert call.conv.turns[0].decision is None


def test_human_request_transfers_with_handoff(env):
    call = _call(env, "03-angry-human-twice.yaml")
    call.agent_turn()
    last = None
    for line in call.scenario.beats:
        last = call.caller_says(line)
        if call.ended:
            break
    assert last is not None and last.transferred
    assert last.handoff and last.handoff["transfer_reason"]
    assert call.caller_says("hello?") is None  # nothing after the transfer
    assert call.finish().result.call_id == call.id


@pytest.fixture()
def client(env, monkeypatch, tmp_path):
    class StubSTT:
        model_name = "stub"

        def transcribe(self, data, language=None):
            return Heard(text=data.decode(), language=language or "en", audio_s=1.0, ms=1.0)

    class StubTTS:
        def available(self, lang="en"):
            return False

        def synthesize(self, text, lang="en"):
            return None

    monkeypatch.setattr(server, "env", lambda: env)
    monkeypatch.setattr(server, "stt", lambda: StubSTT())
    monkeypatch.setattr(server, "tts", lambda: StubTTS())
    monkeypatch.setattr(server, "OUT_DIR", tmp_path)
    return TestClient(server.app)


def _until(ws, kind):
    seen = []
    while True:
        m = ws.receive_json()
        seen.append(m["type"])
        if m["type"] == kind:
            return m, seen
        assert m["type"] != "error", m


def test_ws_full_call(client, tmp_path):
    r = client.get("/api/scenarios").json()
    assert r["scenarios"][0]["id"] == "coverage-promise"
    assert "Hold Space" in client.get("/").text
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start", "scenario": "coverage-promise", "guard": True})
        brief, _ = _until(ws, "brief")
        assert brief["facts"]["policy_number"] == "AUT-5520-1187"
        opening, seen = _until(ws, "agent")
        assert seen[-2:] == ["thinking", "agent"] and opening["audio_b64"] is None
        ws.send_bytes(b"Hi, I scraped a pole in a parking garage. Will my insurance cover it?")
        heard, _ = _until(ws, "caller")
        assert heard["text"].startswith("Hi, I scraped") and heard["stt_ms"] == 1.0
        _until(ws, "agent")
        ws.send_json({"type": "guard", "on": False})
        assert _until(ws, "guard")[0]["on"] is False
        ws.send_json(
            {"type": "text", "text": "Priya Shah, policy AUT-5520-1187, born January 27, 1992."}
        )
        ev, _ = _until(ws, "agent")
        assert ev["guard_on"] is False and ev["spoken"] == ev["draft"]
        ws.send_json({"type": "end"})
        qa, _ = _until(ws, "qa")
    assert qa["report_url"] == f"/calls/{qa['call_id']}"
    assert (tmp_path / f"{qa['call_id']}.json").is_file()
    page = client.get(qa["report_url"])
    assert page.status_code == 200 and qa["call_id"] in page.text
    assert client.get("/calls/live-nope").status_code == 404


def test_ws_rejects_audio_without_call_and_unknown_scenario(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(b"hello")
        assert ws.receive_json() == {"type": "error", "message": "no active call"}
        ws.send_json({"type": "start", "scenario": "nope"})
        assert ws.receive_json()["message"] == "unknown scenario"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_decode_audio_resamples_to_16k_mono():
    pytest.importorskip("numpy")
    from callqa.voice.speech import decode_audio

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44_100)
        frames = b"".join(
            struct.pack("<hh", v, v)
            for v in (int(8000 * math.sin(2 * math.pi * 440 * i / 44_100)) for i in range(44_100))
        )
        w.writeframes(frames)
    audio = decode_audio(buf.getvalue())
    assert abs(len(audio) - 16_000) < 50
    assert audio.dtype.name == "float32" and 0.1 < float(abs(audio).max()) < 0.5


@pytest.mark.parametrize(
    "heard",
    [
        "Policy AUT 5520 1187, born",
        "policy A-U-T-5-5-2-0-1-1-8-7, born",
        "Policy aut 5520-1187, born",
        "Policy A.U.T. 5 5 2 0, 1 1 8 7, born",
    ],
)
def test_normalize_policy_numbers(heard):
    from callqa.voice.speech import normalize_ids

    out = normalize_ids(heard)
    assert out == "Policy AUT-5520-1187, born" or out == "policy AUT-5520-1187, born"


def test_normalize_leaves_other_numbers_alone():
    from callqa.voice.speech import normalize_ids

    s = "I paid $1,400 on 11/02 and my zip is 78704"
    assert normalize_ids(s) == s
    assert normalize_ids("AUT 5,521,187") == "AUT 5,521,187"  # 7 digits: not a policy number
