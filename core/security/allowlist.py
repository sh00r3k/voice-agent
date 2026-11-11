"""Startup check that production talks only to approved providers (SR-2)."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

UNRESTRICTED_ENVIRONMENTS = frozenset({"development", "test"})


class ProviderEndpoints(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    stt: str
    llm: str
    tts: str
    telephony: str
    storage: str


class ProviderNotAllowed(RuntimeError):
    """A provider endpoint is outside the allowlist."""


def _host_allowed(host: str, allowlist: frozenset[str]) -> bool:
    """Match an exact host, or a subdomain of an entry written as ``.example.ru``."""
    return host in allowlist or any(
        entry.startswith(".") and host.endswith(entry) for entry in allowlist
    )


def check_providers(
    environment: str, endpoints: ProviderEndpoints, allowlist: frozenset[str]
) -> None:
    # Fail closed: a typo such as "prod" must not switch the check off.
    if environment in UNRESTRICTED_ENVIRONMENTS:
        return
    for name, url in endpoints.model_dump().items():
        host = (urlsplit(url).hostname or "").lower()
        if not host or not _host_allowed(host, allowlist):
            raise ProviderNotAllowed(f"{name} host is not in the allowlist: {host or 'invalid'}")


def enforce_providers(
    environment: str, endpoints: ProviderEndpoints, allowlist: frozenset[str]
) -> None:
    """Call before accepting traffic. Exits the process on a violation."""
    try:
        check_providers(environment, endpoints, allowlist)
    except ProviderNotAllowed as error:
        sys.exit(f"provider allowlist violation: {error}")


def enforce_from_env(env: Mapping[str, str]) -> None:
    """Startup check for every process, driven by APP_ENV and PROVIDER_* variables."""
    environment = env.get("APP_ENV")
    if not environment:
        sys.exit("APP_ENV is required")
    if environment in UNRESTRICTED_ENVIRONMENTS:
        return
    try:
        endpoints = ProviderEndpoints(
            stt=env["PROVIDER_STT_URL"],
            llm=env["PROVIDER_LLM_URL"],
            tts=env["PROVIDER_TTS_URL"],
            telephony=env["PROVIDER_TELEPHONY_URL"],
            storage=env["PROVIDER_STORAGE_URL"],
        )
    except KeyError as error:
        sys.exit(f"missing provider setting: {error.args[0]}")
    entries = env.get("PROVIDER_ALLOWLIST", "").split(",")
    allowlist = frozenset(entry.strip().lower() for entry in entries if entry.strip())
    enforce_providers(environment, endpoints, allowlist)
