from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from spikes.stack.bench import measure, to_telephone, tokens
from spikes.stack.phrases import CATEGORIES, Phrase, generate, number_words


class Echo:
    def transcribe(self, phrase: Phrase) -> str:
        return phrase.text


class DropNumbers:
    def transcribe(self, phrase: Phrase) -> str:
        return "меня зовут"


def test_set_is_deterministic_and_covers_categories() -> None:
    phrases = generate()
    assert phrases == generate()
    assert {phrase.category for phrase in phrases} == set(CATEGORIES)
    assert len({phrase.id for phrase in phrases}) == len(phrases) == 200


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0, "ноль"), (7, "семь"), (13, "тринадцать"), (40, "сорок"),
        (125, "сто двадцать пять"), (900, "девятьсот"),
    ],
)
def test_number_words(value: int, words: str) -> None:
    assert number_words(value) == words


def test_digits_and_words_compare_equal() -> None:
    assert tokens("Дом 125") == tokens("дом сто двадцать пять")


def test_perfect_transcriber_has_zero_error() -> None:
    report = measure(Echo(), generate(5))
    assert (report.wer, report.number_wer) == (0.0, 0.0)


def test_lost_numbers_are_counted() -> None:
    phrases = [Phrase("1", "numbers", "мой номер сто двадцать пять")]
    assert measure(DropNumbers(), phrases).number_wer == 1.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_audio_is_converted_to_telephone_format(tmp_path: Path) -> None:
    source, target = tmp_path / "a.wav", tmp_path / "b.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1",
         str(source)],
        check=True,
    )
    to_telephone(source, target)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels",
         "-of", "csv=p=0", str(target)],
        check=True, capture_output=True, text=True,
    )
    assert probe.stdout.strip() == "pcm_mulaw,8000,1"
