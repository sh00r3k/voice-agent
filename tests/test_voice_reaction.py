"""The recap prepared while the caller speaks (local stand) and how a reply starts with it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

from apps.voice.reaction import Reactor, acceptable
from apps.voice.resilient import ResilientLLMService
from core.providers.base import ChatMessage, ToolCall
from core.providers.fakes import FakeLLM
from core.providers.resilience import LlmPolicy


class RecapLLM:
    """Answers each recap request with a fixed text, after a delay; records what it was asked."""

    def __init__(
        self, reply: str = "Так, стоматология, три филиала, секунду.", delay: float = 0.01
    ):
        self.reply = reply
        self.delay = delay
        self.asked: list[str] = []

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str | ToolCall]:
        self.asked.append(messages[-1].content)
        await asyncio.sleep(self.delay)
        yield self.reply


LONG = "У меня стоматология три филиала и около двухсот звонков в день"


async def test_recap_from_a_draft_is_reused_when_it_covers_the_phrase() -> None:
    llm = RecapLLM()
    reactor = Reactor(llm)
    reactor.draft("У меня стоматология три филиала")
    reactor.draft("У меня стоматология три филиала и около")  # too little growth: no new recap
    reactor.draft(LONG)
    task = reactor.take(LONG)
    assert task is not None and await task == "Так, стоматология, три филиала…"
    # The first draft was superseded before it ran: only the fuller one went to the model.
    assert llm.asked == [LONG]


async def test_a_stale_draft_is_replaced_by_a_recap_of_the_whole_phrase() -> None:
    llm = RecapLLM()
    reactor = Reactor(llm)
    reactor.draft("У меня стоматология три филиала")
    final = LONG + " и ещё мы хотим понять сколько это будет стоить для сети"
    task = reactor.take(final)
    assert task is not None
    await task
    assert llm.asked[-1] == final


async def test_sentences_of_one_turn_add_up() -> None:
    llm = RecapLLM()
    reactor = Reactor(llm)
    reactor.sentence("У меня стоматология.")
    reactor.draft("Три филиала и двести звонков")
    assert llm.asked == []  # the task has not run yet
    await asyncio.sleep(0.05)
    assert llm.asked == ["У меня стоматология. Три филиала и двести звонков"]


async def test_short_replies_get_no_recap() -> None:
    reactor = Reactor(RecapLLM())
    assert reactor.take("Да, верно") is None


def test_a_recap_that_commits_or_prices_is_dropped() -> None:
    assert acceptable("Так, три филиала, секунду.") == "Так, три филиала…"
    assert acceptable("Так, про качество ответов, сейчас расскажу") == "Так, про качество ответов…"
    assert acceptable("Анна, очень приятно…") == "Анна, очень приятно…"
    for bad in (
        "Конечно, сделаю",
        "Так, подписка пятнадцать тысяч рублей",
        "Сколько филиалов?",
        "Хорошо, я его убежу вернуть деньги",
        # From a live call: the recap narrated the caller instead of talking to them.
        "Так, человек не знает, как посчитать, и спрашивает совета, секунду…",
        "Так, агент, по словам человека, нормально дожимает по продажам, секунду…",
        "Так, человек представился Плюшкиным и говорит, что продаёт плюшки, секунду…",
        "Клиент просит перезвонить, секунду",
    ):
        assert acceptable(bad) is None


async def test_reply_starts_with_the_recap_then_the_answer() -> None:
    reactor = Reactor(RecapLLM(delay=0))
    reactor.draft(LONG)
    await asyncio.sleep(0.02)
    service = ResilientLLMService(
        FakeLLM(tokens=("Подписка ", "за филиал."), first_token_delay=0.2),
        None,
        lambda: asyncio.sleep(0),
        filler=b"filler",
        policy=LlmPolicy(filler_after=0.05, no_answer_after_filler=1.0, stall=1.0),
        reactor=reactor,
    )
    frame = LLMContextFrame(LLMContext(messages=[{"role": "user", "content": LONG}]))
    down, _ = await run_test(service, frames_to_send=[frame, SleepFrame(sleep=0.6)])
    text = [f.text for f in down if isinstance(f, LLMTextFrame)]
    assert text[0] == "Так, стоматология, три филиала… "
    assert "".join(text[1:]) == "Подписка за филиал."
