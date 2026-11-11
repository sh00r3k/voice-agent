"""Provider adapters of the local stand (ADR-0009) against stub servers. Synthetic data only."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

from core.packs.schema import ArgSpec, ToolSpec
from core.providers.base import ChatMessage, ProviderError, ProviderTimeout, ToolCall
from core.providers.http_speech import TOKEN_HEADER, ModelServerSTT, ModelServerTTS
from core.providers.openai_llm import OpenAICompatibleLLM, tool_schema, wire_messages

BOOK = ToolSpec(
    name="book_slot",
    description="Записать на слот",
    args={
        "slot_id": ArgSpec(type="string", max_length=40),
        "note": ArgSpec(type="string", required=False),
    },
    side_effect=True,
)


def sse(*chunks: object) -> bytes:
    lines = [": OPENROUTER PROCESSING", ""]
    for chunk in chunks:
        lines += [f"data: {json.dumps(chunk, ensure_ascii=False)}", ""]
    lines += ["data: [DONE]", ""]
    return "\n".join(lines).encode()


def text_chunk(text: str) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


def llm(handler: httpx.MockTransport, tools: tuple[ToolSpec, ...] = ()) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        base_url="https://llm.test/api/v1", api_key="k", model="m", tools=tools, transport=handler
    )


async def collect(stream: AsyncIterator[str | ToolCall]) -> list[str | ToolCall]:
    return [item async for item in stream]


async def test_text_streams_token_by_token_and_tools_are_offered() -> None:
    seen: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(
            200, content=sse(text_chunk("Здравствуйте"), text_chunk(", чем помочь?"))
        )

    out = await collect(
        llm(httpx.MockTransport(handle), (BOOK,)).stream([ChatMessage("user", "алло")])
    )

    assert out == ["Здравствуйте", ", чем помочь?"]
    assert seen["stream"] is True and seen["auth"] == "Bearer k"
    assert seen["tools"] == [tool_schema(BOOK)]


async def test_tool_call_is_assembled_from_split_deltas() -> None:
    def call(name: str = "", args: str = "") -> dict[str, object]:
        fn = {"name": name, "arguments": args} if name else {"arguments": args}
        return {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": fn}]}}]}

    # Some providers split the name too, not only the arguments.
    body = sse(
        call("book_"),
        call("slot"),
        call(args='{"slot_'),
        call(args='id": "s1"}'),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))

    assert await collect(llm(transport).stream([])) == [ToolCall("book_slot", {"slot_id": "s1"})]


async def test_broken_tool_arguments_are_a_provider_error() -> None:
    body = sse(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"name": "book_slot", "arguments": '{"slot_id": '},
                            }
                        ]
                    },
                }
            ]
        }
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    with pytest.raises(ProviderError, match="llm.tool_arguments_invalid"):
        await collect(llm(transport).stream([]))


async def test_tool_schema_marks_required_and_limits() -> None:
    schema = tool_schema(BOOK)["function"]
    assert schema["parameters"]["required"] == ["slot_id"]
    assert schema["parameters"]["properties"]["slot_id"] == {"type": "string", "maxLength": 40}


def test_tool_result_travels_as_a_system_note() -> None:
    wired = wire_messages([ChatMessage("tool", "slot_taken")])
    assert wired[0]["role"] == "system" and wired[0]["content"].endswith("slot_taken")


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(429, content=b"{}"), "llm.http_429"),
        (
            httpx.Response(200, content=sse({"error": {"code": 502}, "choices": []})),
            "llm.stream_error",
        ),
        (httpx.Response(200, content=b"data: {not json\n\n"), "llm.bad_chunk"),
    ],
)
async def test_failures_carry_only_a_code(response: httpx.Response, error: str) -> None:
    with pytest.raises(ProviderError, match=error) as caught:
        await collect(
            llm(httpx.MockTransport(lambda _: response)).stream([ChatMessage("user", "секрет")])
        )
    assert "секрет" not in str(caught.value)


async def test_timeout_is_a_provider_timeout() -> None:
    def slow(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ProviderTimeout):
        await collect(llm(httpx.MockTransport(slow)).stream([]))


async def test_tts_returns_pcm_in_small_chunks_with_the_token() -> None:
    pcm = bytes(range(256)) * 30  # 7680 bytes

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers[TOKEN_HEADER] == "t"
        assert json.loads(request.content) == {"text": "Добрый день", "speaker": "xenia"}
        return httpx.Response(200, content=pcm)

    tts = ModelServerTTS("http://gpu.test", "t", transport=httpx.MockTransport(handle))
    chunks = [c async for c in tts.synthesize("Добрый день")]

    assert b"".join(chunks) == pcm and [len(c) for c in chunks] == [3200, 3200, 1280]


async def test_tts_error_is_a_provider_error() -> None:
    tts = ModelServerTTS(
        "http://gpu.test", "t", transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    with pytest.raises(ProviderError, match="tts.http_500"):
        _ = [c async for c in tts.synthesize("x")]


async def test_stt_streams_audio_and_yields_finals_with_unique_ids() -> None:
    received: list[bytes] = []

    async def server(socket: ServerConnection) -> None:
        assert socket.request is not None and socket.request.headers[TOKEN_HEADER] == "t"
        async for message in socket:
            if isinstance(message, bytes):
                received.append(message)
                if len(received) == 2:
                    await socket.send(
                        json.dumps({"type": "final", "id": 1, "text": "запишите меня"})
                    )
            elif json.loads(message)["type"] == "end":
                await socket.send(json.dumps({"type": "final", "id": 2, "text": "на завтра"}))
                await socket.close()

    async def audio() -> AsyncIterator[bytes]:
        for chunk in (b"\x00\x01" * 160, b"\x02\x03" * 160, b"\x04\x05" * 160):
            yield chunk
            await asyncio.sleep(0.01)

    async with serve(server, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        stt = ModelServerSTT(f"ws://127.0.0.1:{port}/stt", "t")
        first = [t async for t in stt.transcribe(audio())]
        second = [t async for t in stt.transcribe(audio())]

    assert [t.text for t in first] == ["запишите меня", "на завтра"]
    assert all(t.is_final for t in first) and len(received) == 6
    # A reconnect restarts the server's count; the supervisor must still see new ids.
    assert {t.utterance_id for t in first}.isdisjoint({t.utterance_id for t in second})


async def test_stt_server_error_and_refused_connection_are_provider_errors() -> None:
    async def failing(socket: ServerConnection) -> None:
        await socket.send(json.dumps({"type": "error"}))

    async def audio() -> AsyncIterator[bytes]:
        yield b"\x00\x00"
        await asyncio.sleep(1)

    async with serve(failing, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        with pytest.raises(ProviderError, match="stt.server_error"):
            _ = [
                t
                async for t in ModelServerSTT(f"ws://127.0.0.1:{port}/stt", "t").transcribe(audio())
            ]
    with pytest.raises(ProviderError):
        _ = [t async for t in ModelServerSTT("ws://127.0.0.1:1/stt", "t").transcribe(audio())]
