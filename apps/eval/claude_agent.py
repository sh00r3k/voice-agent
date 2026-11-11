"""A golden-run agent on the local Claude Code CLI (`claude -p`), billed to the subscription.

Each turn is one CLI call: the request's first system message is the system prompt, the rest
is rendered as a tagged transcript in one user message, in order, so a prefix that is stable
for the context strategy is also a stable prefix on the wire and Claude Code's prompt cache
can reuse it. Usage (fresh, cache-read, cache-written tokens), API time and the list-price
cost come back from the CLI's JSON envelope.

The CLI runs from a neutral directory with no setting sources, so no CLAUDE.md, hooks, skills
or MCP servers reach the model. Responses are cached on disk by request hash: a rerun after a
crash or a report change costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.providers.base import ChatMessage
from core.sim.golden.runner import Hint, Reply

TAGS = {"system": "система", "user": "звонящий", "assistant": "агент", "tool": "система"}
ANSWER = (
    "Ответь репликой агента на последнюю реплику звонящего. Выведи только текст, который "
    "агент произнесёт вслух, без пометок и пояснений."
)
DEFAULT_CACHE = Path.home() / ".cache" / "agents" / "voice-agent" / "golden-cache"
DEFAULT_WORKDIR = Path.home() / ".cache" / "agents" / "voice-agent" / "claude-wd"


def render(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    """(system prompt, transcript). Constant text goes last so it never breaks the prefix."""
    system, rest = messages[0].content, messages[1:]
    body = [
        f"<{TAGS.get(m.role, m.role)}>\n{m.content}\n</{TAGS.get(m.role, m.role)}>" for m in rest
    ]
    return system, "\n\n".join([*body, ANSWER])


def _usage(envelope: dict[str, Any]) -> dict[str, float]:
    usage = envelope.get("usage") or {}
    keys = (
        "input_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "output_tokens",
    )
    out = {key: float(usage.get(key, 0)) for key in keys}
    out["duration_api_ms"] = float(envelope.get("duration_api_ms", 0))
    out["total_cost_usd"] = float(envelope.get("total_cost_usd", 0))
    return out


class ClaudeCodeAgent:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        cache_dir: Path = DEFAULT_CACHE,
        workdir: Path = DEFAULT_WORKDIR,
        timeout: float = 240.0,
        binary: str = "claude",
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.workdir = workdir
        self.timeout = timeout
        self.binary = shutil.which(binary) or binary
        cache_dir.mkdir(parents=True, exist_ok=True)
        workdir.mkdir(parents=True, exist_ok=True)

    def command(self, system: str) -> list[str]:
        return [
            self.binary, "-p", "--output-format", "json", "--model", self.model,
            "--tools", "", "--strict-mcp-config", "--no-session-persistence",
            "--setting-sources", "", "--system-prompt", system,
        ]  # fmt: skip

    def __call__(self, messages: list[ChatMessage], hint: Hint) -> Reply:
        system, prompt = render(messages)
        key = hashlib.sha256(json.dumps([self.model, system, prompt]).encode()).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            envelope = json.loads(cached.read_text("utf-8"))
            return Reply(
                str(envelope.get("result", "")).strip(), {**_usage(envelope), "from_disk": 1}
            )
        env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE_CODE_SESSION")}
        last_error = ""
        for _ in range(3):
            try:
                proc = subprocess.run(
                    self.command(system), input=prompt, capture_output=True, text=True,
                    timeout=self.timeout, cwd=self.workdir, env=env,
                )  # fmt: skip
            except subprocess.TimeoutExpired:
                last_error = "timeout"
                continue
            if proc.returncode == 0:
                envelope = json.loads(proc.stdout)
                if not envelope.get("is_error") and envelope.get("subtype") == "success":
                    cached.write_text(json.dumps(envelope, ensure_ascii=False), "utf-8")
                    return Reply(str(envelope.get("result", "")).strip(), _usage(envelope))
                last_error = str(envelope.get("result") or envelope.get("subtype"))[:200]
            else:
                last_error = f"exit {proc.returncode}: {proc.stderr[-200:]}"
        raise RuntimeError(f"claude CLI failed: {last_error}")
