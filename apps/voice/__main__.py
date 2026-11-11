"""Voice worker: python -m apps.voice

Requires APP_ENV, DATABASE_URL_VOICE (role app_voice), REDIS_URL, MEDIA_TOKEN_SECRET,
VOICE_WORKER_ID (host:port the telephony provider reaches). Real provider adapters arrive
after the stack spike ADR; until then only VOICE_PROVIDERS=fake outside production runs.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Sequence
from typing import Any

import redis.asyncio as aioredis
import uvicorn
from psycopg_pool import ConnectionPool

from apps.voice.app import DrainingServer, VoiceRuntime, create_voice_app
from apps.voice.dialog import load_call_dialog
from apps.voice.pipeline import silence_framework_logs
from apps.voice.session import CallProviders, CallSession
from apps.voice.state import DEFAULT_CALLS_PER_PROCESS, WorkerRegistry
from apps.voice.store import CallRef, load_settings
from core.integrations.jobs import load_adapter_factory
from core.packs.schema import ToolSpec
from core.providers.fakes import FakeLLM, FakeMediaProtocol, FakeSTT, FakeTelephony, FakeTTS
from core.providers.http_speech import ModelServerSTT, ModelServerTTS
from core.providers.openai_llm import OpenAICompatibleLLM
from core.providers.resilience import LlmPolicy
from core.security.allowlist import UNRESTRICTED_ENVIRONMENTS, enforce_from_env
from core.security.logs import configure_logging


def fake_providers() -> CallProviders:
    return CallProviders(
        llm=FakeLLM(tokens=("Здравствуйте.",)),
        llm_fallback=None,
        tts=FakeTTS(),
        tts_fallback=None,
        stt=[FakeSTT(connections=[[]])],
        telephony=FakeTelephony(),
        protocol=FakeMediaProtocol(),
    )


def local_providers(env: Any, tools: Sequence[ToolSpec]) -> CallProviders:
    """The local stand (ADR-0009): model-gpu for speech, an OpenAI-compatible LLM, browser phone."""
    token = env["MODEL_GPU_TOKEN"]
    speech = env.get("MODEL_GPU_URL", "http://127.0.0.1:8300").rstrip("/")
    llm: Any
    if env.get("LLM_PROVIDER") == "claude-code":
        # A Claude Code login on the stand host; an optional dependency.
        from apps.voice.claude_code_llm import ClaudeCodeLLM

        llm = ClaudeCodeLLM(
            model=env.get("CLAUDE_MODEL", "claude-opus-5-5"),
            tools=tools,
            effort=env.get("CLAUDE_EFFORT") or None,
            cwd=env.get("CLAUDE_CODE_CWD") or None,
        )
    else:
        llm = OpenAICompatibleLLM(
            base_url=env.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=env["LLM_API_KEY"],
            model=env.get("LLM_MODEL", "openai/gpt-4o-mini"),
            tools=tools,
            # Explicit cache breakpoints for gateways and models that need them (Anthropic).
            cache_control=env.get("LLM_CACHE_CONTROL") == "on",
        )
    policy = None
    reactor = None
    if env.get("LLM_PROVIDER") == "claude-code" and env.get("REACTOR", "on") == "on":
        from apps.voice.claude_code_llm import ClaudeCodeLLM
        from apps.voice.reaction import Reactor

        # A second, fast session turns the caller's drafts into a recap while they speak.
        reactor = Reactor(
            ClaudeCodeLLM(
                model=env.get("REACTOR_MODEL", "claude-haiku-5-5"),
                cwd=env.get("CLAUDE_CODE_CWD") or None,
            )
        )
    if env.get("LLM_PROVIDER") == "claude-code":
        # A Claude Code session answers slower than an API: the stand waits longer before
        # treating the model as down. The product's limits stay as they are.
        policy = LlmPolicy(
            filler_after=0.7,
            no_answer_after_filler=float(env.get("CLAUDE_FIRST_TOKEN_S", "6")),
            stall=float(env.get("CLAUDE_STALL_S", "4")),
        )
    return CallProviders(
        reactor=reactor,
        llm_policy=policy,
        llm=llm,
        llm_fallback=None,
        tts=ModelServerTTS(speech, token, speaker=env.get("TTS_SPEAKER", "xenia")),
        tts_fallback=None,
        # Drafts every 1.2 s of speech feed the reactor; without one they are not asked for.
        stt=[
            ModelServerSTT(
                speech.replace("http", "ws", 1)
                + ("/stt?draft_ms=1200" if reactor is not None else "/stt"),
                token,
            )
        ],
        telephony=FakeTelephony(),
        protocol=FakeMediaProtocol(),
    )


def resolve_providers(env: Any, tools: Sequence[ToolSpec] = ()) -> CallProviders:
    # Fail closed: only an explicit fake or the local stand, and never in production.
    mode = env.get("VOICE_PROVIDERS")
    if env.get("APP_ENV") in UNRESTRICTED_ENVIRONMENTS:
        if mode == "fake":
            return fake_providers()
        if mode == "local":
            return local_providers(env, tools)
    sys.exit("provider adapters for production follow the spike ADR: VOICE_PROVIDERS=fake|local")


def main() -> None:
    configure_logging()
    enforce_from_env(os.environ)
    silence_framework_logs()

    pool = ConnectionPool(os.environ["DATABASE_URL_VOICE"], min_size=1, max_size=4, open=True)
    redis: Any = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    worker_id = os.environ["VOICE_WORKER_ID"]
    capacity = int(os.environ.get("VOICE_CALLS_PER_PROCESS", DEFAULT_CALLS_PER_PROCESS))
    secret = os.environ["MEDIA_TOKEN_SECRET"].encode()
    host = os.environ.get("VOICE_BIND_HOST", "0.0.0.0")  # noqa: S104 - container listener
    port = int(worker_id.rsplit(":", 1)[1])
    adapters = load_adapter_factory(os.environ)

    async def make_session(ref: CallRef, returning_call: bool) -> CallSession:
        def load() -> Any:
            with pool.connection() as conn:
                settings = load_settings(conn, ref.tenant_id, ref.location_id)
                dialog = load_call_dialog(
                    conn,
                    ref.tenant_id,
                    ref.call_id,
                    settings.timezone,
                    ref=ref,
                    pool=pool,
                    adapters=adapters,
                )
                return settings, dialog

        settings, dialog = await asyncio.to_thread(load)
        return CallSession(
            ref,
            settings,
            resolve_providers(
                os.environ, dialog.gateway.specs if dialog.gateway is not None else ()
            ),
            redis,
            pool,
            dialog=dialog,
            returning_call=returning_call,
        )

    runtime = VoiceRuntime(
        worker_id=worker_id,
        capacity=capacity,
        token_secret=secret,
        registry=WorkerRegistry(redis),
        make_session=make_session,
    )
    limit = os.environ.get("VOICE_DRAIN_LIMIT_SECONDS")
    if limit is not None:
        runtime.drain_limit = float(limit)
    config = uvicorn.Config(
        create_voice_app(runtime), host=host, port=port, log_config=None, access_log=False
    )
    DrainingServer(config, runtime).run()


if __name__ == "__main__":
    main()
