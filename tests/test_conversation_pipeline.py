"""The guardrail behind the voice pipeline contract, and its latency on a fake transport."""

from __future__ import annotations

from pathlib import Path

from pipecat.frames.frames import LLMFullResponseEndFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.tests.utils import run_test

from apps.voice.processors import FragmentGuardrail
from core.dialog.machine import DialogMachine
from core.guardrail.engine import GuardrailEngine, as_pipeline_guardrail
from core.guardrail.facts import StaticFacts
from core.packs.loader import guardrail_config, load_pack
from core.sim.runner import run_regression

MANIFEST = load_pack(Path(__file__).parent.parent / "packs" / "reference")
CALL_ID = "11111111-1111-4111-8111-111111111111"
# The design target is 2-5 ms. The ceiling is looser so a loaded CI box does not flake.
P95_CEILING_MS = 25.0


def machine() -> DialogMachine:
    now = MANIFEST.regression.now
    engine = GuardrailEngine(
        guardrail_config(MANIFEST),
        StaticFacts(MANIFEST.regression.facts.snapshot(now)),
        now=lambda: now,
    )
    dialog = DialogMachine(MANIFEST, CALL_ID, engine)
    dialog.commit_disclosures(list(dialog.state.pending_disclosures), interrupted=False)
    return dialog


async def test_wrong_price_never_reaches_the_tts_side() -> None:
    dialog = machine()
    reply = dialog.begin_reply()
    processor = FragmentGuardrail(as_pipeline_guardrail(dialog.engine, lambda: reply))
    received, _ = await run_test(
        Pipeline([processor]),
        frames_to_send=[
            LLMTextFrame("Консультация стоит две тысячи рублей. "),
            LLMTextFrame("Записать вас? "),
            LLMFullResponseEndFrame(),
        ],
    )
    spoken = " ".join(f.text for f in received if isinstance(f, LLMTextFrame))
    assert "3 500 рублей" in spoken
    assert "две тысячи" not in spoken


async def test_replacement_silences_the_rest_of_the_stream() -> None:
    dialog = machine()
    reply = dialog.begin_reply()
    processor = FragmentGuardrail(as_pipeline_guardrail(dialog.engine, lambda: reply))
    received, _ = await run_test(
        Pipeline([processor]),
        frames_to_send=[
            LLMTextFrame("Гарантирую результат. "),
            LLMTextFrame("Вы записаны на завтра. "),
            LLMFullResponseEndFrame(),
        ],
    )
    spoken = " ".join(f.text for f in received if isinstance(f, LLMTextFrame))
    assert "обещать" in spoken.lower()
    assert "записаны" not in spoken


async def test_guardrail_latency_on_real_rules() -> None:
    report = await run_regression(MANIFEST)
    ordered = sorted(report.latencies_ms)
    p95 = ordered[int(len(ordered) * 0.95)]
    assert len(ordered) >= 30
    assert p95 < P95_CEILING_MS, f"p95={p95:.2f}ms"
