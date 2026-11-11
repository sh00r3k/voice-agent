"""LLM providers. Select with CALLQA_PROVIDER=claude|openai|fake."""

from __future__ import annotations

import os

from callqa.providers.base import (
    Completion,
    DiskCache,
    LLMProvider,
    ProviderError,
    extract_json,
    structured_call,
)
from callqa.providers.claude_cli import ClaudeCLIProvider
from callqa.providers.fake import FakeProvider
from callqa.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "ClaudeCLIProvider",
    "Completion",
    "DiskCache",
    "FakeProvider",
    "LLMProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "extract_json",
    "get_provider",
    "structured_call",
]


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or os.environ.get("CALLQA_PROVIDER", "claude")).lower()
    if name in ("claude", "claude-cli"):
        return ClaudeCLIProvider()
    if name in ("openai", "openai-compat"):
        return OpenAICompatProvider()
    if name == "fake":
        return FakeProvider()
    raise ValueError(f"unknown provider {name!r} (claude|openai|fake)")
