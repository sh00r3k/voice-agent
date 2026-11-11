"""model-gpu: GigaAM speech recognition and Silero synthesis on one GPU (ADR-0009).

    MODEL_GPU_TOKEN=... python server.py            # listens on 127.0.0.1:8300

WS  /stt  PCM16 mono 8 kHz frames in; {"type":"final","id":n,"text":...} out.
          A text frame {"type":"end"} flushes the last phrase and closes.
POST /tts {"text":..., "speaker":...} -> PCM16 mono 8 kHz.
GET /healthz.

Runs from its own venv (requirements.txt), not the product image. Logs carry no text (SR-1).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import tempfile
import time
import wave
from typing import Any, Literal

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("model-gpu")

TOKEN = os.environ.get("MODEL_GPU_TOKEN", "")
DEVICE = os.environ.get("MODEL_GPU_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
STT_MODEL = os.environ.get("MODEL_GPU_STT", "v3_e2e_rnnt")
# "hf": Sber's own Hugging Face repo, pinned to a commit so its remote code cannot change under
# us. "cdn": the gigaam package's download (its certificate expired on 2026-11-04).
STT_SOURCE = os.environ.get("MODEL_GPU_STT_SOURCE", "hf")
HF_REPO = "ai-sage/GigaAM-v3"
HF_REVISION = os.environ.get(
    "MODEL_GPU_STT_REVISION", "7655ad717f8122257385bb4b2f373db3697e8680"  # branch e2e_rnnt
)
TTS_MODEL = os.environ.get("MODEL_GPU_TTS", "v5_ru")
IN_RATE = 8000
ASR_RATE = 16000
VAD_WINDOW = 512  # samples at 16 kHz, what Silero VAD expects
SILENCE_MS = int(os.environ.get("MODEL_GPU_SILENCE_MS", "500"))
MAX_PHRASE_S = 20  # GigaAM short-form limit is 25 s

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_models: dict[str, Any] = {}
# One GPU, one model call at a time: concurrent calls only queue on the device anyway.
_gpu = asyncio.Lock()


def _authorized(token: str | None) -> bool:
    return bool(TOKEN) and token is not None and hmac.compare_digest(token, TOKEN)


def _load() -> None:
    from silero_vad import load_silero_vad

    started = time.monotonic()
    if STT_SOURCE == "hf":
        from transformers import AutoModel

        asr = AutoModel.from_pretrained(HF_REPO, revision=HF_REVISION, trust_remote_code=True)
        _models["asr"] = asr.to(torch.device(DEVICE)).eval()
    else:
        import gigaam

        _models["asr"] = gigaam.load_model(
            STT_MODEL, device=DEVICE, fp16_encoder=DEVICE == "cuda"
        )
    _models["vad"] = load_silero_vad()
    tts, _ = torch.hub.load(
        "snakers4/silero-models", "silero_tts", language="ru", speaker=TTS_MODEL, trust_repo=True
    )
    tts.to(torch.device(DEVICE))
    _models["tts"] = tts
    log.info("models loaded device=%s in %.1fs", DEVICE, time.monotonic() - started)


def _to_16k(pcm: bytes, rate: int = IN_RATE) -> np.ndarray:
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if rate == ASR_RATE:
        return samples
    # Linear interpolation is enough for telephone-band speech.
    positions = np.arange(len(samples) * 2) / 2.0
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)


def _recognize(wav16k: np.ndarray) -> str:
    wrapper = _models["asr"]
    # The Hugging Face wrapper holds the gigaam model; the package returns it directly.
    model = getattr(wrapper, "model", wrapper)
    try:
        wav = torch.from_numpy(wav16k).unsqueeze(0).to(model._device).to(model._dtype)
        length = torch.full([1], wav.shape[-1], device=model._device)
        with torch.inference_mode():
            encoded, encoded_len = model(wav, length)
            result = model.decoding.decode(model.head, encoded, encoded_len)
        first = result[0]
        return str(first[0] if isinstance(first, tuple) else first)
    except (AttributeError, TypeError, IndexError):
        # The in-memory path differs between GigaAM versions; the file path is public API.
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            with wave.open(file.name, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(ASR_RATE)
                out.writeframes((np.clip(wav16k, -1, 1) * 32767).astype("<i2").tobytes())
            answer = wrapper.transcribe(file.name)
        return str(getattr(answer, "text", answer))


class _Phrases:
    """Silero VAD over a stream: collects one phrase, hands it over after a pause."""

    def __init__(self, rate: int = IN_RATE, silence_ms: int = SILENCE_MS) -> None:
        from silero_vad import VADIterator

        self._rate = rate
        self.started = False  # set when a phrase begins; the caller resets it after reading
        self.since_draft = 0  # samples of speech since the last draft transcription

        self._vad = VADIterator(
            _models["vad"], sampling_rate=ASR_RATE, min_silence_duration_ms=silence_ms
        )
        self._pending = np.zeros(0, dtype=np.float32)
        self._phrase: list[np.ndarray] = []
        self._speaking = False

    def feed(self, pcm: bytes) -> list[np.ndarray]:
        done: list[np.ndarray] = []
        self._pending = np.concatenate([self._pending, _to_16k(pcm, self._rate)])
        while len(self._pending) >= VAD_WINDOW:
            window, self._pending = self._pending[:VAD_WINDOW], self._pending[VAD_WINDOW:]
            event = self._vad(torch.from_numpy(window))
            if event and "start" in event:
                self._speaking = True
                self.started = True
            if self._speaking:
                self._phrase.append(window)
                self.since_draft += VAD_WINDOW
            too_long = len(self._phrase) * VAD_WINDOW >= MAX_PHRASE_S * ASR_RATE
            if (event and "end" in event) or too_long:
                done.extend(self.flush())
        return done

    def draft(self) -> np.ndarray | None:
        """The phrase so far, while it is still being spoken."""
        if not self._speaking or len(self._phrase) * VAD_WINDOW < ASR_RATE:
            return None
        self.since_draft = 0
        return np.concatenate(self._phrase)

    def flush(self) -> list[np.ndarray]:
        self.since_draft = 0
        phrase, self._phrase, self._speaking = self._phrase, [], False
        self._vad.reset_states()
        # A click or a cough under 0.3 s is not a phrase.
        if phrase and len(phrase) * VAD_WINDOW >= 0.3 * ASR_RATE:
            return [np.concatenate(phrase)]
        return []


@app.on_event("startup")
async def startup() -> None:
    if not TOKEN:
        raise RuntimeError("MODEL_GPU_TOKEN is not set")
    await asyncio.to_thread(_load)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok" if "tts" in _models else "loading", "device": DEVICE}


@app.websocket("/stt")
async def stt(socket: WebSocket) -> None:
    if not _authorized(socket.headers.get("x-model-token")):
        await socket.close(code=1008)
        return
    rate = int(socket.query_params.get("rate", IN_RATE))
    if rate not in (IN_RATE, ASR_RATE):
        await socket.close(code=1003)
        return
    # How long a pause ends a phrase: shorter answers sooner, longer cuts the caller less.
    silence = min(max(int(socket.query_params.get("silence_ms", SILENCE_MS)), 250), 1500)
    # Opt-in drafts of the phrase while it is spoken, every `draft_ms` of speech.
    draft_every = int(socket.query_params.get("draft_ms", "0")) * ASR_RATE // 1000
    await socket.accept()
    phrases = _Phrases(rate, silence)
    count = 0

    async def send(found: list[np.ndarray]) -> None:
        nonlocal count
        for phrase in found:
            started = time.monotonic()
            async with _gpu:
                text = await asyncio.to_thread(_recognize, phrase)
            count += 1
            log.info(
                "stt phrase=%d audio_ms=%d infer_ms=%d",
                count, len(phrase) * 1000 // ASR_RATE, (time.monotonic() - started) * 1000,
            )
            if text.strip():
                await socket.send_text(json.dumps({"type": "final", "id": count, "text": text}))

    try:
        while True:
            message = await socket.receive()
            if message.get("type") == "websocket.disconnect":
                return
            if message.get("bytes"):
                found = phrases.feed(message["bytes"])
                if phrases.started:
                    # Lets a client stop talking the moment the caller starts (barge-in).
                    phrases.started = False
                    await socket.send_text(json.dumps({"type": "speech_start"}))
                await send(found)
                if draft_every and phrases.since_draft >= draft_every:
                    so_far = phrases.draft()
                    if so_far is not None:
                        async with _gpu:
                            text = await asyncio.to_thread(_recognize, so_far)
                        if text.strip():
                            await socket.send_text(
                                json.dumps({"type": "interim", "id": count + 1, "text": text})
                            )
            elif message.get("text") and json.loads(message["text"]).get("type") == "end":
                await send(phrases.flush())
                await socket.close()
                return
    except WebSocketDisconnect:
        return
    except Exception as error:  # noqa: BLE001 - the client must hear about it, not hang
        log.error("stt failed: %s", type(error).__name__)
        try:
            await socket.send_text(json.dumps({"type": "error"}))
            await socket.close(code=1011)
        except RuntimeError:
            pass


XTTS_URL = os.environ.get("XTTS_URL", "http://127.0.0.1:8301").rstrip("/")
SILERO_VOICES = {
    "xenia": "Ксения", "kseniya": "Ксения 2", "baya": "Бая", "aidar": "Айдар",
    "eugene": "Евгений", "random": "Случайный",
}
_XTTS_VOICE = re.compile(r"^(x\d{2}|c_[a-z0-9_]{1,30})$")


class TtsBody(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    speaker: str = Field(default="xenia", pattern=r"^[a-z0-9_]{1,40}$")
    sample_rate: Literal[8000, 24000, 48000] = IN_RATE


_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)")
_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_SYMBOLS = {"₽": " рублей", "%": " процентов", "№": "номер ", "+": " плюс "}


# Silero reads Cyrillic only: Latin is silently skipped. Common words have a fixed reading,
# capital abbreviations are spelled, the rest follows English reading rules roughly.
_WORDS = {
    "rust": "раст", "python": "пайтон", "git": "гит", "github": "гитхаб", "docker": "докер",
    "google": "гугл", "iphone": "айфон", "apple": "эппл", "ok": "окей", "okay": "окей",
    "user": "юзер", "settings": "сеттингс", "preferences": "префиренсиз", "claude": "клод",
    "code": "код", "hello": "хеллоу", "javascript": "джаваскрипт", "java": "джава",
    "linux": "линукс", "windows": "виндоус", "telegram": "телеграм", "youtube": "ютуб",
    "openai": "опен эй-ай", "chatgpt": "чат джи-пи-ти", "android": "андроид", "wifi": "вайфай",
    "email": "имейл", "world": "уорлд", "compose": "компоуз", "up": "ап", "hub": "хаб",
    "phone": "фон", "server": "сервер", "commit": "коммит", "push": "пуш",
    "prod": "прод", "deploy": "деплой",
    "online": "онлайн", "offline": "офлайн", "the": "зе", "and": "энд",
}
_LETTERS = {
    "A": "эй", "B": "би", "C": "си", "D": "ди", "E": "и", "F": "эф", "G": "джи", "H": "эйч",
    "I": "ай", "J": "джей", "K": "кей", "L": "эл", "M": "эм", "N": "эн", "O": "оу", "P": "пи",
    "Q": "кью", "R": "ар", "S": "эс", "T": "ти", "U": "ю", "V": "ви", "W": "дабл-ю", "X": "экс",
    "Y": "уай", "Z": "зед",
}
_DIGRAPHS = (
    ("tion", "шн"), ("sh", "ш"), ("ch", "ч"), ("th", "з"), ("ph", "ф"), ("oo", "у"), ("ee", "и"),
    ("ea", "и"), ("ck", "к"), ("qu", "кв"), ("ou", "ау"), ("ow", "оу"), ("ai", "эй"), ("ay", "эй"),
    ("igh", "ай"), ("er", "ер"), ("ng", "нг"),
)
_SINGLE = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и",
    "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "у", "x": "кс", "y": "и", "z": "з",
}
_LATIN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def _latin_word(word: str) -> str:
    if word.isupper() and len(word) <= 5:
        return "-".join(_LETTERS[c] for c in word)
    lower = word.lower()
    if lower in _WORDS:
        return _WORDS[lower]
    out, i = "", 0
    while i < len(lower):
        for latin, cyrillic in _DIGRAPHS:
            if lower.startswith(latin, i):
                out, i = out + cyrillic, i + len(latin)
                break
        else:
            out, i = out + _SINGLE.get(lower[i], ""), i + 1
    return out


def cyrillic(text: str) -> str:
    def word(match: re.Match[str]) -> str:
        whole = match.group(0)
        if whole.lower() in _WORDS:
            return _WORDS[whole.lower()]
        return " ".join(_latin_word(part) for part in _CAMEL.split(whole) if part)

    return _LATIN.sub(word, text)


def speakable(text: str) -> str:
    """Silero reads letters only: digits, times, symbols and Latin become Russian words."""
    from num2words import num2words

    text = cyrillic(_THOUSANDS.sub("", text))

    def clock(match: re.Match[str]) -> str:
        hours, minutes = int(match.group(1)), int(match.group(2))
        spoken = num2words(hours, lang="ru")
        if minutes == 0:
            return f"{spoken} ноль-ноль"
        return f"{spoken} {num2words(minutes, lang='ru')}"

    text = _TIME.sub(clock, text)
    for symbol, word in _SYMBOLS.items():
        text = text.replace(symbol, word)

    def number(match: re.Match[str]) -> str:
        raw = match.group(0).replace(",", ".")
        value = float(raw) if "." in raw else int(raw)
        return num2words(value, lang="ru")

    return re.sub(r"\s{2,}", " ", _NUMBER.sub(number, text)).strip()


def _synthesize(text: str, speaker: str, rate: int = IN_RATE) -> bytes:
    audio = _models["tts"].apply_tts(
        text=speakable(text), speaker=speaker, sample_rate=rate, put_accent=True, put_yo=True
    )
    pcm = (audio.detach().cpu().numpy().clip(-1, 1) * 32767).astype("<i2")
    return pcm.tobytes()


@app.get("/voices")
async def voices(x_model_token: str | None = Header(default=None)) -> dict[str, str]:
    """Every voice the stand can speak with: Silero here, XTTS from its own server if it runs."""
    if not _authorized(x_model_token):
        raise HTTPException(401, "unauthorized")
    import httpx

    found = dict(SILERO_VOICES)
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{XTTS_URL}/voices", headers={"X-Model-Token": TOKEN})
        if response.status_code == 200:
            found.update(response.json())
    except httpx.HTTPError:
        pass
    return found


async def _xtts(body: TtsBody) -> Response:
    import httpx

    payload = {"text": speakable(body.text), "speaker": body.speaker,
               "sample_rate": body.sample_rate}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{XTTS_URL}/tts", json=payload, headers={"X-Model-Token": TOKEN}
            )
    except httpx.HTTPError:
        raise HTTPException(503, "xtts_unavailable") from None
    if response.status_code != 200:
        raise HTTPException(response.status_code, "xtts_failed")
    return Response(response.content, media_type="application/octet-stream")


@app.post("/tts")
async def tts(
    body: TtsBody, x_model_token: str | None = Header(default=None)
) -> Response:
    if not _authorized(x_model_token):
        raise HTTPException(401, "unauthorized")
    if _XTTS_VOICE.match(body.speaker):
        return await _xtts(body)
    if body.speaker not in SILERO_VOICES:
        raise HTTPException(404, "unknown_voice")
    started = time.monotonic()
    try:
        async with _gpu:
            pcm = await asyncio.to_thread(_synthesize, body.text, body.speaker, body.sample_rate)
    except (ValueError, RuntimeError) as error:
        log.error("tts failed: %s", type(error).__name__)
        raise HTTPException(500, "tts_failed") from None
    log.info(
        "tts chars=%d audio_ms=%d infer_ms=%d",
        len(body.text), len(pcm) * 500 // body.sample_rate, (time.monotonic() - started) * 1000,
    )
    return Response(pcm, media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("MODEL_GPU_HOST", "127.0.0.1"),
        port=int(os.environ.get("MODEL_GPU_PORT", "8300")),
        log_level="warning",
    )
