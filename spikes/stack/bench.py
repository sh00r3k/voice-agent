"""STT measurement bench: overall WER, WER on numbers, and final-result latency.

Providers implement ``Transcriber``. Audio comes from ``to_telephone``: 8 kHz mono mu-law.
"""

from __future__ import annotations

import re
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from spikes.stack.phrases import NUMBER_WORDS, Phrase, number_words

_TOKEN = re.compile(r"[а-яёa-z0-9]+")
_FEMININE = {"одна": "один", "одну": "один", "две": "два"}


class Transcriber(Protocol):
    def transcribe(self, phrase: Phrase) -> str: ...


@dataclass(frozen=True)
class Report:
    phrases: int
    wer: float
    number_wer: float
    latency_p50_ms: float
    latency_p95_ms: float


def tokens(text: str) -> list[str]:
    """Lowercase and spell digits, so '125' and 'сто двадцать пять' compare equal."""
    result: list[str] = []
    for token in _TOKEN.findall(text.lower().replace("ё", "е")):
        if token.isdigit() and len(token) <= 3 and not (len(token) > 1 and token[0] == "0"):
            result.extend(number_words(int(token)).split())
        else:
            result.append(_FEMININE.get(token, token))
    return result


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def _numbers(words: list[str]) -> list[str]:
    return [word for word in words if word in NUMBER_WORDS]


def _rate(pairs: list[tuple[list[str], list[str]]]) -> float:
    total = sum(len(reference) for reference, _ in pairs)
    return sum(edit_distance(r, h) for r, h in pairs) / total if total else 0.0


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def measure(transcriber: Transcriber, phrases: list[Phrase]) -> Report:
    pairs: list[tuple[list[str], list[str]]] = []
    latencies: list[float] = []
    for phrase in phrases:
        started = time.perf_counter()
        hypothesis = transcriber.transcribe(phrase)
        latencies.append((time.perf_counter() - started) * 1000)
        pairs.append((tokens(phrase.text), tokens(hypothesis)))
    return Report(
        phrases=len(phrases),
        wer=_rate(pairs),
        number_wer=_rate([(_numbers(r), _numbers(h)) for r, h in pairs]),
        latency_p50_ms=statistics.median(latencies),
        latency_p95_ms=percentile(latencies, 0.95),
    )


def to_telephone(source: Path, target: Path) -> None:
    """Convert audio to the telephone format that candidates are measured on."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
         "-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw", str(target)],
        check=True,
    )
