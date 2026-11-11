"""Claude Code as the stand's LLM: streamed text, tool calls from a tag, only new messages sent."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from claude_agent_sdk import ResultMessage

from apps.voice import claude_code_llm
from apps.voice.claude_code_llm import ClaudeCodeLLM
from core.packs.schema import ArgSpec, ToolSpec
from core.providers.base import ChatMessage, ProviderError, ToolCall


class StreamEvent:
    def __init__(self, text: str) -> None:
        self.event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}


class FakeClient:
    sent: list[str] = []
    options: list[Any] = []
    replies: list[list[str]] = []

    def __init__(self, options: Any) -> None:
        FakeClient.options.append(options)

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def interrupt(self) -> None:
        pass

    async def query(self, text: str) -> None:
        FakeClient.sent.append(text)

    async def receive_response(self) -> AsyncIterator[Any]:
        for chunk in FakeClient.replies.pop(0):
            yield StreamEvent(chunk)
        yield result()


@pytest.fixture(autouse=True)
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClient.sent, FakeClient.options, FakeClient.replies = [], [], []
    monkeypatch.setattr(claude_code_llm, "ClaudeSDKClient", FakeClient)


LEAD = ToolSpec(
    name="create_lead", description="Лид", args={"contact_phone": ArgSpec(type="string")}
)


async def collect(llm: ClaudeCodeLLM, messages: list[ChatMessage]) -> list[str | ToolCall]:
    return [item async for item in llm.stream(messages)]


async def test_text_streams_and_the_session_gets_the_system_prompt_once() -> None:
    FakeClient.replies = [["Здравствуйте", ", какой у вас бизнес?"], ["Понял."]]
    llm = ClaudeCodeLLM(model="claude-opus-5-5", tools=[LEAD])
    history = [ChatMessage("system", "Ты продаёшь"), ChatMessage("user", "Привет")]

    assert await collect(llm, history) == ["Здравствуйте", ", какой у вас бизнес?"]
    history += [
        ChatMessage("assistant", "Здравствуйте, какой у вас бизнес?"),
        ChatMessage("user", "Стоматология"),
    ]
    assert await collect(llm, history) == ["Понял."]

    [options] = FakeClient.options
    assert "Ты продаёшь" in options.system_prompt and "create_lead" in options.system_prompt
    assert options.tools == [] and options.setting_sources == []
    # The second turn sends only what the session has not seen.
    assert FakeClient.sent == [
        "Привет",
        "[ты уже сказал] Здравствуйте, какой у вас бизнес?\n\nСтоматология",
    ]


async def test_tool_tag_becomes_a_call_and_is_never_spoken() -> None:
    FakeClient.replies = [
        [
            "Записываю. <to",
            'ol>{"name": "create_lead", "arguments": ',
            '{"contact_phone": "+79000000000"}}</tool>',
        ]
    ]
    llm = ClaudeCodeLLM(model="m", tools=[LEAD])
    out = await collect(llm, [ChatMessage("user", "Да")])
    assert out == ["Записываю. ", ToolCall("create_lead", {"contact_phone": "+79000000000"})]


async def test_a_lone_angle_bracket_is_still_spoken() -> None:
    FakeClient.replies = [["Цена <", "5 минут> условна."]]
    out = await collect(ClaudeCodeLLM(model="m"), [ChatMessage("user", "?")])
    assert "".join(str(x) for x in out) == "Цена <5 минут> условна."


async def test_broken_tool_json_is_a_provider_error() -> None:
    FakeClient.replies = [['<tool>{"name": "create_lead", "arguments": </tool>']]
    with pytest.raises(ProviderError, match="tool_call_invalid"):
        await collect(ClaudeCodeLLM(model="m"), [ChatMessage("user", "Да")])


class SessionClient:
    """Like the real CLI session: one queue of events; an answer not read stays in it."""

    queue: list[Any] = []
    interrupted = 0

    def __init__(self, options: Any) -> None:
        pass

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def interrupt(self) -> None:
        SessionClient.interrupted += 1

    async def query(self, text: str) -> None:
        answer = {
            "Привет": ["Здравствуйте, ", "какой у вас бизнес? ", "Расскажите подробнее."],
            "Пекарня": ["Понял, пекарня."],
        }[text.split("\n\n")[-1]]
        SessionClient.queue += [StreamEvent(chunk) for chunk in answer] + [result()]

    async def receive_response(self) -> AsyncIterator[Any]:
        while SessionClient.queue:
            item = SessionClient.queue.pop(0)
            yield item
            if isinstance(item, ResultMessage):
                return


def result() -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
    )


async def test_an_answer_cut_short_never_leaks_into_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    SessionClient.queue, SessionClient.interrupted = [], 0
    monkeypatch.setattr(claude_code_llm, "ClaudeSDKClient", SessionClient)
    llm = ClaudeCodeLLM(model="m")
    history = [ChatMessage("user", "Привет")]

    stream = llm.stream(history)
    assert await anext(stream) == "Здравствуйте, "
    await stream.aclose()  # the caller barged in: the rest of the answer is never read

    history += [ChatMessage("assistant", "Здравствуйте,"), ChatMessage("user", "Пекарня")]
    second = [x async for x in llm.stream(history)]

    assert second == ["Понял, пекарня."]
    assert SessionClient.interrupted == 1
