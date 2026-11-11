from __future__ import annotations

import json
import logging
import sys

import pytest

from core.security.allowlist import (
    ProviderEndpoints,
    ProviderNotAllowed,
    check_providers,
    enforce_from_env,
    enforce_providers,
)
from core.security.logs import SafeJsonFormatter

ALLOW = frozenset({"stt.example.ru", ".provider.ru"})


def endpoints(llm: str = "https://llm.provider.ru/v1") -> ProviderEndpoints:
    return ProviderEndpoints(
        stt="https://stt.example.ru",
        llm=llm,
        tts="https://tts.provider.ru",
        telephony="wss://sip.provider.ru/media",
        storage="https://s3.provider.ru",
    )


def test_allowed_hosts_pass() -> None:
    assert check_providers("production", endpoints(), ALLOW) is None
    with pytest.raises(ProviderNotAllowed, match="llm"):
        check_providers("production", endpoints("https://llm.other.ru/v1"), ALLOW)


@pytest.mark.parametrize(
    "llm",
    [
        "https://api.openai.com/v1",
        "https://llm.provider.ru.evil.com/v1",
        "https://evilprovider.ru/v1",
        "https://llm.provider.ru@evil.com/v1",
        "not a url",
    ],
)
def test_foreign_or_malformed_llm_is_rejected(llm: str) -> None:
    with pytest.raises(ProviderNotAllowed):
        check_providers("production", endpoints(llm), ALLOW)


def test_process_exits_in_production() -> None:
    with pytest.raises(SystemExit) as error:
        enforce_providers("production", endpoints("https://api.openai.com"), ALLOW)
    assert "llm" in str(error.value)


def test_non_production_is_not_restricted() -> None:
    foreign = endpoints("https://api.openai.com")
    assert enforce_providers("development", foreign, ALLOW) is None
    with pytest.raises(SystemExit):
        enforce_providers("production", foreign, ALLOW)


@pytest.mark.parametrize("environment", ["prod", "Production", "staging", ""])
def test_unknown_environment_fails_closed(environment: str) -> None:
    with pytest.raises(ProviderNotAllowed):
        check_providers(environment, endpoints("https://api.openai.com"), ALLOW)


def production_env(llm: str) -> dict[str, str]:
    return {
        "APP_ENV": "production",
        "PROVIDER_STT_URL": "https://stt.example.ru",
        "PROVIDER_LLM_URL": llm,
        "PROVIDER_TTS_URL": "https://tts.provider.ru",
        "PROVIDER_TELEPHONY_URL": "wss://sip.provider.ru",
        "PROVIDER_STORAGE_URL": "https://s3.provider.ru",
        "PROVIDER_ALLOWLIST": "stt.example.ru, .provider.ru",
    }


def test_env_startup_check_passes_allowed_hosts() -> None:
    assert enforce_from_env(production_env("https://llm.provider.ru")) is None
    env = production_env("https://llm.provider.ru")
    env["APP_ENV"] = "typo"  # An unknown environment must not switch the check off.
    env["PROVIDER_LLM_URL"] = "https://api.openai.com"
    with pytest.raises(SystemExit):
        enforce_from_env(env)


def test_env_startup_check_exits_on_foreign_host() -> None:
    with pytest.raises(SystemExit):
        enforce_from_env(production_env("https://api.openai.com"))


def test_env_startup_check_exits_on_missing_setting() -> None:
    env = production_env("https://llm.provider.ru")
    del env["PROVIDER_TTS_URL"]
    with pytest.raises(SystemExit):
        enforce_from_env(env)


def test_env_startup_check_requires_app_env() -> None:
    with pytest.raises(SystemExit):
        enforce_from_env({})


def render(msg: object, *args: object, exc: bool = False, **extra: object) -> dict[str, object]:
    info = None
    if exc:
        try:
            raise ValueError("Иванов Иван +79161234567")
        except ValueError:
            info = sys.exc_info()
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, msg, args or None, info)
    record.__dict__.update(extra)
    return json.loads(SafeJsonFormatter().format(record))


PII = ("Иванов", "+7916", "79161234567", "болит зуб")


def assert_clean(entry: dict[str, object]) -> None:
    text = json.dumps(entry, ensure_ascii=False)
    assert not any(marker in text for marker in PII)


def test_call_error_keeps_identifiers_only() -> None:
    call_id = "6f9619ff-8b86-4d01-b42d-00cf4fc964ff"
    entry = render("call.failed", call_id=call_id, error_code="stt.timeout", transcript="болит зуб")
    assert entry["event"] == "call.failed"
    assert entry["call_id"] == call_id
    assert entry["error_code"] == "stt.timeout"
    assert "transcript" not in entry
    assert_clean(entry)


def test_free_text_message_is_replaced() -> None:
    entry = render("Клиент Иванов сказал: болит зуб")
    assert entry["event"] == "invalid_event"
    assert_clean(entry)


def test_format_args_are_never_interpolated() -> None:
    assert_clean(render("call.failed %s", "+79161234567"))


def test_exception_is_reduced_to_type() -> None:
    entry = render("call.failed", exc=True)
    assert entry["exception_type"] == "ValueError"
    assert_clean(entry)


@pytest.mark.parametrize(
    "value", ["+79161234567", "79161234567", "7-916-123-45-67", "Иванов Иван", 79161234567]
)
def test_personal_data_in_identifier_is_dropped(value: object) -> None:
    entry = render("call.failed", call_id=value)
    assert "call_id" not in entry


@pytest.mark.parametrize("value", [79161234567, 9161234567, "79161234567"])
def test_phone_in_numeric_field_is_dropped(value: object) -> None:
    assert "job_id" not in render("job.dead", job_id=value)


@pytest.mark.parametrize("message", ["79161234567", "7.916.123.45.67", "call.failed\n"])
def test_phone_or_newline_in_event_is_replaced(message: str) -> None:
    assert render(message)["event"] == "invalid_event"


@pytest.mark.parametrize(
    "value", ["Ivanov.Ivan", "tel.79161234567", "7.916.123.45.67", "bad\n", "Иванов"]
)
def test_personal_data_in_error_code_is_dropped(value: str) -> None:
    assert "error_code" not in render("job.dead", error_code=value)
