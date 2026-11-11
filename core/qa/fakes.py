"""Scripted QA model for tests and synthetic runs. Never talks to a network."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from core.qa.llm import Completion

Answer = BaseModel | str | Exception


class FakeQAModel:
    """Answers each pipeline step from a script: one answer, or a list consumed in order."""

    name = "fake"
    model = "fake-qa"

    def __init__(self, script: Mapping[str, Answer | Sequence[Answer]]) -> None:
        self._script: dict[str, list[Answer]] = {}
        for step, answer in script.items():
            if isinstance(answer, BaseModel | str | Exception):
                self._script[step] = [answer]
            else:
                self._script[step] = list(answer)
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, prompt: str, step: str) -> Completion:
        self.calls.append((step, prompt))
        answers = self._script[step]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else answer.model_dump_json()
        return Completion(text=text, model=self.model)
