import json

import pytest

from callqa.providers import Completion, DiskCache, ProviderError, extract_json, structured_call
from callqa.providers.claude_cli import ClaudeCLIProvider, parse_envelope
from callqa.schemas import LLMJudgment


class Scripted:
    """Provider returning scripted answers; counts calls."""

    name, model, cacheable = "scripted", "s-1", True

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def complete(self, *, system, prompt, step, context):
        self.calls += 1
        return Completion(
            text=self.answers.pop(0),
            model=self.model,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.01,
        )


GOOD = json.dumps({"check_id": "LJ-X", "passed": True, "evidence": ""})


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}


def test_retry_once_on_validation_error(tmp_path):
    p = Scripted('{"check_id": "LJ-X"}', GOOD)
    obj, usage = structured_call(
        p, step="t", system="s", prompt="p", schema=LLMJudgment, cache=DiskCache(tmp_path)
    )
    assert obj.passed is True
    assert p.calls == 2 and usage.attempts == 2
    assert usage.cost_usd == pytest.approx(0.02)


def test_gives_up_after_one_retry():
    p = Scripted("not json", "still not json")
    with pytest.raises(ProviderError):
        structured_call(p, step="t", system="s", prompt="p", schema=LLMJudgment)


def test_disk_cache_makes_rerun_free_but_keeps_original_cost(tmp_path):
    cache = DiskCache(tmp_path)
    p = Scripted(GOOD)
    _, u1 = structured_call(p, step="t", system="s", prompt="p", schema=LLMJudgment, cache=cache)
    _, u2 = structured_call(p, step="t", system="s", prompt="p", schema=LLMJudgment, cache=cache)
    assert p.calls == 1
    assert not u1.cached and u2.cached
    assert u2.cost_usd == u1.cost_usd == 0.01


def test_parse_claude_envelope():
    env = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": '{"ok": true}',
        "total_cost_usd": 0.0042,
        "usage": {
            "input_tokens": 12,
            "output_tokens": 30,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 7,
        },
        "modelUsage": {"claude-haiku-x": {}},
    }
    c = parse_envelope(json.dumps(env))
    assert c.text == '{"ok": true}' and c.cost_usd == 0.0042
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens) == (12, 30, 100)
    assert c.model == "claude-haiku-x"
    with pytest.raises(ProviderError):
        parse_envelope(json.dumps({**env, "is_error": True}))


def test_claude_command_disables_tools_and_uses_model():
    cmd = ClaudeCLIProvider(model="haiku").command("SYS")
    assert cmd[1] == "-p"
    assert cmd[cmd.index("--model") + 1] == "haiku"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--output-format") + 1] == "json"


def test_openai_provider_requires_env(monkeypatch):
    from callqa.providers import OpenAICompatProvider

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        OpenAICompatProvider()
