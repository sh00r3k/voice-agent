"""Provider interface + the structured-call helper (cache, JSON parsing, validation, retry)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from callqa.schemas import LLMUsage


class ProviderError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(Protocol):
    name: str
    model: str
    cacheable: bool

    def complete(
        self, *, system: str, prompt: str, step: str, context: dict[str, Any]
    ) -> Completion:
        """Return the model's text answer. `context` carries structured inputs; real
        providers ignore it, the fake provider uses it instead of reading the prompt."""
        ...


class DiskCache:
    """Content-addressed cache: same provider + model + prompt -> same answer, zero cost."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or os.environ.get("CALLQA_CACHE_DIR", ".cache/llm"))

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.root / key[:2] / f"{key}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        p = self.root / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> Any:
    """Models sometimes wrap JSON in fences or add a sentence. Take the outermost object."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(t[start : end + 1])


def _complete_cached(
    provider: LLMProvider,
    cache: DiskCache | None,
    *,
    system: str,
    prompt: str,
    step: str,
    context: dict[str, Any],
) -> tuple[Completion, bool, int]:
    use_cache = cache is not None and provider.cacheable
    key = DiskCache.key(provider.name, provider.model, system, prompt)
    if use_cache and (hit := cache.get(key)):
        return Completion(**hit), True, 0
    t0 = time.monotonic()
    comp = provider.complete(system=system, prompt=prompt, step=step, context=context)
    latency = int((time.monotonic() - t0) * 1000)
    if use_cache:
        d = comp.__dict__.copy()
        d["raw"] = {}
        cache.put(key, d)
    return comp, False, latency


def structured_call[T: BaseModel](
    provider: LLMProvider,
    *,
    step: str,
    system: str,
    prompt: str,
    schema: type[T],
    context: dict[str, Any] | None = None,
    cache: DiskCache | None = None,
    post_validate: Callable[[T], None] | None = None,
) -> tuple[T, LLMUsage]:
    """Ask for JSON matching `schema`; validate; on failure retry once with the error."""
    context = context or {}
    usage = LLMUsage(step=step, provider=provider.name, model=provider.model)
    cur_prompt = prompt
    last_err: Exception | None = None
    all_cached = True
    for attempt in (1, 2):
        comp, cached, latency = _complete_cached(
            provider, cache, system=system, prompt=cur_prompt, step=step, context=context
        )
        all_cached &= cached
        usage.model = comp.model or usage.model
        usage.input_tokens += comp.input_tokens
        usage.output_tokens += comp.output_tokens
        usage.cache_read_tokens += comp.cache_read_tokens
        usage.cache_creation_tokens += comp.cache_creation_tokens
        usage.cost_usd = round(usage.cost_usd + comp.cost_usd, 6)
        usage.latency_ms += latency
        usage.attempts = attempt
        try:
            obj = schema.model_validate(extract_json(comp.text))
            if post_validate:
                post_validate(obj)
            usage.cached = all_cached
            return obj, usage
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            cur_prompt = (
                f"{prompt}\n\nYOUR PREVIOUS ANSWER WAS INVALID:\n{str(e)[:1500]}\n"
                "Return the corrected JSON object only."
            )
    raise ProviderError(f"{step}: invalid output after retry: {last_err}")
