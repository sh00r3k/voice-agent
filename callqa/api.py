"""FastAPI app: the post-call webhook surface.

POST /calls/analyze   transcript (+ optional CRM record) in, CallResult out
POST /guardrail/check real-time hook: checks a draft agent turn before TTS
                      (allow / rewrite / block_and_transfer, with latency fields)
GET  /report          HTML report over everything analyzed (out dir + this process)
GET  /health

Run: uvicorn callqa.api:app --reload
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from callqa.config import MockCRM
from callqa.guardrail import CallState, Guardrail, GuardrailDecision
from callqa.pipeline import Pipeline
from callqa.providers import ProviderError, get_provider
from callqa.report import render_html
from callqa.schemas import CallResult, CallTranscript, PolicyRecord, Turn

app = FastAPI(title="Insurance Call QA & Guardrails", version="0.1.0")
OUT_DIR = Path(os.environ.get("CALLQA_OUT_DIR", "out"))
_results: dict[str, CallResult] = {}


class AnalyzeRequest(BaseModel):
    call: CallTranscript
    crm_record: PolicyRecord | None = None


class GuardrailRequest(BaseModel):
    history: list[Turn] = []
    draft: str
    policy_number: str | None = Field(None, description="looked up in the CRM")
    crm_record: PolicyRecord | None = Field(None, description="takes precedence over lookup")
    state: CallState | None = Field(
        None, description="call state from the orchestrator; unknown fields skip their check"
    )
    infer_state: bool = Field(False, description="rebuild the state from history instead")
    use_llm: bool | None = Field(None, description="override config llm.enabled")


# The decision still carries `allow` and `flags`, like the first version of this endpoint.
GuardrailResponse = GuardrailDecision


class _InlineCRM(MockCRM):
    """CRM view that prefers a record sent with the request (caller already looked it up)."""

    def __init__(self, base: MockCRM, record: PolicyRecord):
        self._by_number = {**base._by_number, record.policy_number: record}


@lru_cache(maxsize=1)
def _pipeline() -> Pipeline:
    return Pipeline(get_provider())


@lru_cache(maxsize=1)
def _guardrail() -> Guardrail:
    pipe = _pipeline()
    return Guardrail(provider=pipe.provider, cache=pipe.cache)


@app.get("/health")
def health() -> dict[str, str]:
    p = _pipeline().provider
    return {"status": "ok", "provider": f"{p.name}:{p.model}"}


@app.post("/calls/analyze", response_model=CallResult)
def analyze(req: AnalyzeRequest) -> CallResult:
    pipe = _pipeline()
    if req.crm_record:
        pipe = Pipeline(
            pipe.provider,
            crm=_InlineCRM(pipe.crm, req.crm_record),
            settings=pipe.s,
            cache=pipe.cache,
        )
    try:
        result = pipe.analyze(req.call)
    except ProviderError as ex:
        raise HTTPException(status_code=502, detail=str(ex)) from ex
    _results[result.call_id] = result
    return result


@app.post("/guardrail/check", response_model=GuardrailResponse)
def guardrail(req: GuardrailRequest) -> GuardrailDecision:
    g = _guardrail()
    policy = req.crm_record or _pipeline().crm.get(req.policy_number)
    state = g.infer_state(req.history, policy) if req.infer_state else req.state
    return g.check(req.draft, req.history, policy, state, use_llm=req.use_llm)


@app.get("/report", response_class=HTMLResponse)
def report() -> str:
    merged: dict[str, CallResult] = {}
    calls_dir = OUT_DIR / "calls"
    if calls_dir.exists():
        for p in sorted(calls_dir.glob("*.json")):
            r = CallResult.model_validate_json(p.read_text())
            merged[r.call_id] = r
    merged.update(_results)
    return render_html(list(merged.values()))
