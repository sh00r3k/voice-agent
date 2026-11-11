"""Live voice demo: browser mic -> local STT -> demo agent -> guardrail -> local TTS,
then post-call QA on hang-up.

Run: python -m callqa voice   (http://127.0.0.1:8765)

WebSocket /ws, JSON text frames unless noted:
  client -> {"type":"start","scenario":id,"guard":bool}
            binary frame: one caller utterance (webm/opus or wav), push-to-talk
            {"type":"text","text":...}      typed caller line (no mic needed)
            {"type":"guard","on":bool}      switch the guardrail mid-call
            {"type":"end"}                  hang up -> post-call QA
  server -> brief, caller {text, stt_ms}, thinking, agent {...AgentEvent, audio_b64,
            tts_ms}, qa {...}, error {message}
Speech, LLM and QA calls block, so they run in worker threads.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from callqa.config import MockCRM
from callqa.guardrail import Guardrail
from callqa.pipeline import Pipeline
from callqa.providers import DiskCache, ProviderError, get_provider
from callqa.report import render_html
from callqa.schemas import CallResult
from callqa.sim.models import Scenario
from callqa.sim.runner import SimEnv
from callqa.sim.scenarios import load_scenarios
from callqa.voice.session import AgentEvent, LiveCall
from callqa.voice.speech import STT, TTS, SpeechError

log = logging.getLogger("callqa.voice")
ROOT = Path(__file__).resolve().parent.parent.parent
STATIC = Path(__file__).resolve().parent / "static"
SCENARIO_DIR = Path(os.environ.get("CALLQA_SCENARIOS", ROOT / "data" / "scenarios"))
OUT_DIR = Path(os.environ.get("CALLQA_LIVE_OUT", ROOT / "out-live"))
# the scenarios that make the demo: a stale fact to catch, a transfer, a Spanish caller
DEMO_ORDER = ["coverage-promise", "angry-human-twice", "vague-thing-broke", "spanish-speaker"]

app = FastAPI(title="callqa live voice demo")
_results: dict[str, CallResult] = {}


@lru_cache(maxsize=1)
def scenarios() -> dict[str, Scenario]:
    found = {s.id: s for s in load_scenarios(sorted(SCENARIO_DIR.glob("*.yaml")))}
    first = [found[i] for i in DEMO_ORDER if i in found]
    return {s.id: s for s in first + [s for s in found.values() if s not in first]}


@lru_cache(maxsize=1)
def env() -> SimEnv:
    provider = get_provider()
    crm, cache = MockCRM(), DiskCache()
    return SimEnv(
        provider=provider,
        cache=cache,
        guardrail=Guardrail(provider=provider, cache=cache),
        crm=crm,
        pipeline=Pipeline(provider, crm=crm, cache=cache),
    )


@lru_cache(maxsize=1)
def stt() -> STT:
    return STT()


@lru_cache(maxsize=1)
def tts() -> TTS:
    return TTS()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/scenarios")
def list_scenarios() -> JSONResponse:
    t = tts()
    return JSONResponse(
        {
            "provider": env().label,
            "stt": stt().model_name,
            "tts": {lang: t.available(lang) for lang in ("en", "es")},
            "scenarios": [
                {"id": s.id, "title": s.title, "language": s.language} for s in scenarios().values()
            ],
        }
    )


@app.get("/calls/{call_id}", response_class=HTMLResponse)
def call_report(call_id: str) -> HTMLResponse:
    r = _results.get(call_id)
    if r is None:
        p = OUT_DIR / f"{call_id}.json"
        if not p.is_file() or p.parent.resolve() != OUT_DIR.resolve():
            return HTMLResponse("not found", status_code=404)
        r = CallResult.model_validate_json(p.read_text())
    return HTMLResponse(render_html([r], title=f"Live call {call_id}"))


async def _speak(ev: AgentEvent) -> dict[str, Any]:
    out = ev.as_dict()
    try:
        audio = await asyncio.to_thread(tts().synthesize, ev.spoken, ev.language)
    except Exception as ex:  # TTS must never kill the call: the page falls back
        log.warning("tts failed: %s", ex)
        audio = None
    if audio:
        out["audio_b64"], out["tts_ms"] = base64.b64encode(audio[0]).decode(), audio[1]
    else:
        out["audio_b64"], out["tts_ms"] = None, None
    return out


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    await sock.accept()
    call: LiveCall | None = None

    async def send(obj: dict[str, Any]) -> None:
        await sock.send_json(obj)

    async def agent(fn, *args) -> None:  # type: ignore[no-untyped-def]
        await send({"type": "thinking"})
        try:
            ev = await asyncio.to_thread(fn, *args)
        except ProviderError as ex:
            await send({"type": "error", "message": f"agent LLM failed: {ex}"})
            return
        if ev is not None:
            await send(await _speak(ev))

    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if call is None or call.ended:
                    await send({"type": "error", "message": "no active call"})
                    continue
                try:
                    heard = await asyncio.to_thread(
                        stt().transcribe, msg["bytes"], call.scenario.language
                    )
                except SpeechError as ex:
                    await send({"type": "error", "message": str(ex)})
                    continue
                await send({"type": "caller", "text": heard.text, "stt_ms": heard.ms,
                            "audio_s": heard.audio_s})  # fmt: skip
                if heard.text:
                    await agent(call.caller_says, heard.text)
                continue

            data = json.loads(msg.get("text") or "{}")
            kind = data.get("type")
            if kind == "start":
                s = scenarios().get(data.get("scenario", ""))
                if s is None:
                    await send({"type": "error", "message": "unknown scenario"})
                    continue
                call = LiveCall(s, env(), guard_on=bool(data.get("guard", True)))
                await send(call.brief())
                await agent(call.agent_turn)
            elif kind == "text" and call and not call.ended:
                text = str(data.get("text", ""))[:1000]
                await send({"type": "caller", "text": text, "stt_ms": None})
                await agent(call.caller_says, text)
            elif kind == "guard" and call:
                call.guard_on = bool(data.get("on"))
                await send({"type": "guard", "on": call.guard_on})
            elif kind == "end" and call:
                await send({"type": "grading"})
                try:
                    outcome = await asyncio.to_thread(call.finish)
                except (ProviderError, RuntimeError) as ex:
                    await send({"type": "error", "message": f"post-call QA failed: {ex}"})
                    continue
                _results[call.id] = outcome.result
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                (OUT_DIR / f"{call.id}.json").write_text(outcome.result.model_dump_json(indent=2))
                await send({**outcome.as_dict(), "report_url": f"/calls/{call.id}"})
                call = None
            else:
                await send({"type": "error", "message": f"unexpected message {kind!r}"})
    except WebSocketDisconnect:
        pass


def run(host: str = "127.0.0.1", port: int = 8765, warm: bool = True) -> None:
    import uvicorn

    if warm:  # load models before the first caller speaks, not during
        print(f"loading STT ({stt().model_name}) ...", flush=True)
        stt().warm_up()
        for lang in ("en", "es"):
            tts().synthesize("Ready.", lang)
    print(f"voice demo on http://{host}:{port}  (agent: {env().label})", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
