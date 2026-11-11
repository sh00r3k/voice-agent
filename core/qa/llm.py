"""LLM access for QA: an interface, validated JSON calls, and one allowlisted adapter.

Errors carry only the step name: model output and transcripts must not reach logs (SR-1).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from core.security.allowlist import ProviderEndpoints, check_providers

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_ERROR_FEEDBACK_LIMIT = 1500


class QAModelError(RuntimeError):
    """The model failed or kept answering invalid JSON. The message holds no call content."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str


class QAModel(Protocol):
    name: str
    model: str

    def complete(self, *, system: str, prompt: str, step: str) -> Completion: ...


def extract_json(text: str) -> object:
    """Models sometimes wrap JSON in fences or add a sentence. Take the outermost object."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def structured_call[T: BaseModel](
    model: QAModel,
    *,
    step: str,
    system: str,
    prompt: str,
    schema: type[T],
    post_validate: Callable[[T], None] | None = None,
) -> T:
    """Ask for JSON matching ``schema``. An invalid answer gets one retry with the error."""
    current = prompt
    for _ in range(2):
        answer = model.complete(system=system, prompt=current, step=step)
        try:
            parsed = schema.model_validate(extract_json(answer.text))
            if post_validate is not None:
                post_validate(parsed)
            return parsed
        except (ValidationError, ValueError) as error:
            feedback = str(error)[:_ERROR_FEEDBACK_LIMIT]
            current = (
                f"{prompt}\n\nПРЕДЫДУЩИЙ ОТВЕТ НЕВЕРЕН:\n{feedback}\n"
                "Верни только исправленный JSON-объект."
            )
    raise QAModelError(f"{step}: invalid output after retry")


class OpenAICompatibleQAModel:
    """OpenAI-compatible chat endpoint. Build it with ``model_from_env`` to enforce SR-2."""

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        client: httpx.Client | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def complete(self, *, system: str, prompt: str, step: str) -> Completion:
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
            response = self._client.post(self._url, headers=self._headers, json=body)
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            raise QAModelError(f"{step}: provider call failed") from None
        if not isinstance(text, str):
            raise QAModelError(f"{step}: provider returned no text")
        return Completion(text=text, model=str(data.get("model", self.model)))


def model_from_env(env: Mapping[str, str]) -> OpenAICompatibleQAModel:
    """Build the QA model. Outside dev and test the host must be on the allowlist (SR-2)."""
    environment = env.get("APP_ENV")
    if not environment:
        raise QAModelError("APP_ENV is required")
    try:
        url, key, model = env["QA_LLM_URL"], env["QA_LLM_API_KEY"], env["QA_LLM_MODEL"]
    except KeyError as error:
        raise QAModelError(f"missing setting: {error.args[0]}") from None
    entries = env.get("PROVIDER_ALLOWLIST", "").split(",")
    allowlist = frozenset(entry.strip().lower() for entry in entries if entry.strip())
    # The QA endpoint is the only one this process uses, so all roles are checked against it.
    endpoints = ProviderEndpoints(stt=url, llm=url, tts=url, telephony=url, storage=url)
    check_providers(environment, endpoints, allowlist)
    return OpenAICompatibleQAModel(url, key, model)
