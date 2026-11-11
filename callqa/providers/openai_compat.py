"""Any OpenAI-compatible chat completions endpoint (OpenAI, Azure, vLLM, LiteLLM, gateways).

Implemented so the module is not tied to one vendor. Not exercised in this demo: the
default provider is the local Claude CLI. Credentials come from the environment only.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from callqa.providers.base import Completion, ProviderError


class OpenAICompatProvider:
    name = "openai-compat"
    cacheable = True

    def __init__(self, model: str | None = None, timeout_s: float = 60.0):
        self.base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("CALLQA_OPENAI_MODEL", "gpt-4o-mini")
        # Optional price hints for cost tracking, USD per 1M tokens.
        self.price_in = float(os.environ.get("CALLQA_OPENAI_PRICE_IN", "0"))
        self.price_out = float(os.environ.get("CALLQA_OPENAI_PRICE_OUT", "0"))
        self.timeout_s = timeout_s
        if not self.base_url or not self.api_key:
            raise ProviderError("set OPENAI_BASE_URL and OPENAI_API_KEY in the environment")

    def complete(
        self, *, system: str, prompt: str, step: str, context: dict[str, Any]
    ) -> Completion:
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
                timeout=self.timeout_s,
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"openai-compat {step}: {e}") from e
        data = r.json()
        u = data.get("usage") or {}
        tin, tout = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        return Completion(
            text=data["choices"][0]["message"]["content"],
            model=data.get("model", self.model),
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=(tin * self.price_in + tout * self.price_out) / 1e6,
        )
