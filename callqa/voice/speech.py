"""Local speech: faster-whisper for STT, Piper for TTS. No cloud, no keys.

Both load lazily on first use, so the server starts fast and tests never touch them.
Audio from the browser (webm/opus, or anything ffmpeg reads) is decoded with the system
ffmpeg to 16 kHz mono float32; PyAV is not used.

Config (env):
  CALLQA_MODELS_DIR   ~/.cache/callqa/models  (piper/<voice>.onnx, hf/hub for whisper)
  CALLQA_STT_MODEL    base     (tiny, base, small, ...; base: ~1 s per 8 s of speech on CPU)
  CALLQA_STT_THREADS  min(16, cpu count)
  CALLQA_TTS_EN       en_US-lessac-medium
  CALLQA_TTS_ES       es_MX-claude-high
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16_000


def models_dir() -> Path:
    return Path(os.environ.get("CALLQA_MODELS_DIR", Path.home() / ".cache/callqa/models"))


class SpeechError(RuntimeError):
    pass


def decode_audio(data: bytes) -> Any:
    """Any container ffmpeg reads -> 16 kHz mono float32 numpy array."""
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SpeechError("ffmpeg not found on PATH")
    p = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-i", "pipe:0",
         "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=data, capture_output=True, timeout=30,
    )  # fmt: skip
    if p.returncode != 0:
        raise SpeechError(f"ffmpeg could not decode audio: {p.stderr[-300:]!r}")
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0


# Whisper writes a policy number read out loud as "AUT 5520 1187", "A-U-T-5-5-2-0..." or,
# when it hears a quantity, "AUT 5,520,1187". Collapse any of these to the CRM format.
_POLICY = re.compile(
    r"\b(A[\s.-]*U[\s.-]*T|H[\s.-]*O[\s.-]*M)[\s.,-]*(\d(?:[\s.,-]*\d){7})(?!\d)", re.I
)
STT_PROMPT = (
    "Phone call to Lakeshore Insurance Agency. Policy numbers such as HOM-1234-5678 are read "
    "letter by letter and digit by digit."
)


def normalize_ids(text: str) -> str:
    def fix(m: re.Match[str]) -> str:
        prefix = re.sub(r"[^A-Za-z]", "", m.group(1)).upper()
        d = re.sub(r"\D", "", m.group(2))
        return f"{prefix}-{d[:4]}-{d[4:]}"

    return _POLICY.sub(fix, text)


@dataclass
class Heard:
    text: str
    language: str
    audio_s: float
    ms: float


class STT:
    def __init__(self, model: str | None = None, threads: int | None = None):
        self.model_name = model or os.environ.get("CALLQA_STT_MODEL", "base")
        self.threads = threads or int(
            os.environ.get("CALLQA_STT_THREADS", min(16, os.cpu_count() or 4))
        )
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self.threads,
                    download_root=str(models_dir() / "hf" / "hub"),
                )
            return self._model

    def warm_up(self) -> None:
        import numpy as np

        self._load().transcribe(np.zeros(SAMPLE_RATE, np.float32), language="en")

    def transcribe(self, data: bytes, language: str | None = None) -> Heard:
        t0 = time.perf_counter()
        audio = decode_audio(data)
        segments, info = self._load().transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
            without_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=STT_PROMPT,
        )
        text = normalize_ids(" ".join(s.text.strip() for s in segments).strip())
        return Heard(
            text=text,
            language=info.language,
            audio_s=round(len(audio) / SAMPLE_RATE, 2),
            ms=round((time.perf_counter() - t0) * 1000, 1),
        )


class TTS:
    """Piper voices per language. `available` is False when no voice file is on disk:
    the page then falls back to the browser's speechSynthesis."""

    def __init__(self, voices: dict[str, str] | None = None):
        self.voices = voices or {
            "en": os.environ.get("CALLQA_TTS_EN", "en_US-lessac-medium"),
            "es": os.environ.get("CALLQA_TTS_ES", "es_MX-claude-high"),
        }
        self._loaded: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _path(self, lang: str) -> Path:
        return models_dir() / "piper" / f"{self.voices.get(lang, self.voices['en'])}.onnx"

    def available(self, lang: str = "en") -> bool:
        return self._path(lang).exists()

    def _voice(self, lang: str) -> Any:
        key = lang if lang in self.voices else "en"
        with self._lock:
            if key not in self._loaded:
                from piper import PiperVoice

                self._loaded[key] = PiperVoice.load(self._path(key))
            return self._loaded[key]

    def synthesize(self, text: str, lang: str = "en") -> tuple[bytes, float] | None:
        if not text.strip() or not self.available(lang if lang in self.voices else "en"):
            return None
        t0 = time.perf_counter()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            self._voice(lang).synthesize_wav(text, w)
        return buf.getvalue(), round((time.perf_counter() - t0) * 1000, 1)
