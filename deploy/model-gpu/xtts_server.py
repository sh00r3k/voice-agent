"""XTTS-v2 voices for the local stand: python xtts_server.py  (127.0.0.1:8301)

The model-gpu server forwards voices whose id starts with "x" (built-in speakers, x01…) or
"c_" (cloned from ~/voice-stand/voices/<name>.wav) here, with text already made speakable.
Its own venv: coqui-tts pins differ from GigaAM's. XTTS is CPML-licensed: non-commercial use
only, so it stays on the local stand and never reaches the product (ADR-0009).
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xtts")

TOKEN = os.environ.get("MODEL_GPU_TOKEN", "")
VOICES = Path(os.environ.get("XTTS_VOICES", Path.home() / "voice-stand" / "voices"))
MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
NATIVE_RATE = 24000

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_state: dict[str, object] = {}
_gpu = asyncio.Lock()


def _load() -> None:
    from TTS.api import TTS

    started = time.monotonic()
    tts = TTS(MODEL).to("cuda" if torch.cuda.is_available() else "cpu")
    _state["tts"] = tts
    _state["speakers"] = sorted(tts.speakers or [])
    log.info("xtts loaded, %d speakers, %.1fs", len(_state["speakers"]), time.monotonic() - started)


def speakers() -> dict[str, str]:
    """Stable ids for the built-in speakers and the cloned voices on disk."""
    names: list[str] = _state.get("speakers", [])  # type: ignore[assignment]
    voices = {f"x{i + 1:02d}": name for i, name in enumerate(names)}
    for sample in sorted(VOICES.glob("*.wav")):
        voices[f"c_{sample.stem.lower()}"] = f"{sample.stem} (клон)"
    return voices


def _resample(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == NATIVE_RATE:
        return audio
    positions = np.arange(0, len(audio) - 1, NATIVE_RATE / rate)
    return np.interp(positions, np.arange(len(audio)), audio)


def _synthesize(text: str, voice: str, rate: int) -> bytes:
    tts = _state["tts"]
    if voice.startswith("c_"):
        sample = VOICES / f"{voice[2:]}.wav"
        if not sample.exists():
            raise ValueError("unknown cloned voice")
        audio = tts.tts(text=text, speaker_wav=str(sample), language="ru")  # type: ignore[attr-defined]
    else:
        name = speakers().get(voice)
        if name is None:
            raise ValueError("unknown voice")
        audio = tts.tts(text=text, speaker=name, language="ru")  # type: ignore[attr-defined]
    samples = _resample(np.asarray(audio, dtype=np.float32), rate)
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


@app.on_event("startup")
async def startup() -> None:
    if not TOKEN:
        raise RuntimeError("MODEL_GPU_TOKEN is not set")
    await asyncio.to_thread(_load)


class Body(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    speaker: str = Field(pattern=r"^(x\d{2}|c_[a-z0-9_]{1,30})$")
    sample_rate: int = Field(default=24000)


@app.get("/voices")
async def voices(x_model_token: str | None = Header(default=None)) -> dict[str, str]:
    if not (TOKEN and x_model_token and hmac.compare_digest(x_model_token, TOKEN)):
        raise HTTPException(401, "unauthorized")
    return speakers()


@app.post("/tts")
async def tts(body: Body, x_model_token: str | None = Header(default=None)) -> Response:
    if not (TOKEN and x_model_token and hmac.compare_digest(x_model_token, TOKEN)):
        raise HTTPException(401, "unauthorized")
    if body.sample_rate not in (8000, 24000, 48000):
        raise HTTPException(422, "sample_rate")
    started = time.monotonic()
    try:
        async with _gpu:
            pcm = await asyncio.to_thread(_synthesize, body.text, body.speaker, body.sample_rate)
    except ValueError as error:
        raise HTTPException(404, str(error)) from None
    log.info(
        "xtts %s chars=%d audio_ms=%d infer_ms=%d", body.speaker, len(body.text),
        len(pcm) * 500 // body.sample_rate, (time.monotonic() - started) * 1000,
    )
    return Response(pcm, media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("XTTS_PORT", "8301")),
                log_level="warning")
