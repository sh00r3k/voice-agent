"""Claude via the local Claude Code CLI (`claude -p`), billed to the subscription.

No API key, no SDK: the CLI is a subprocess. `--output-format json` returns an envelope with
`result` (model text), `usage` and `total_cost_usd`, which we surface as cost per call.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from callqa.providers.base import Completion, ProviderError


class ClaudeCLIProvider:
    name = "claude-cli"
    cacheable = True

    def __init__(self, model: str | None = None, timeout_s: int = 180, binary: str = "claude"):
        self.model = model or os.environ.get("CALLQA_CLAUDE_MODEL", "haiku")
        self.timeout_s = timeout_s
        self.binary = shutil.which(binary) or binary
        # Run from a neutral working dir so the CLI does not pick up project files.
        self.workdir = Path(os.environ.get("CALLQA_CLAUDE_WORKDIR", Path.cwd()))

    def command(self, system: str) -> list[str]:
        return [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--model",
            self.model,
            "--tools",
            "",  # pure text completion, no agent tools
            "--strict-mcp-config",  # no MCP servers
            "--no-session-persistence",
            "--system-prompt",
            system,
        ]

    def complete(
        self, *, system: str, prompt: str, step: str, context: dict[str, Any]
    ) -> Completion:
        try:
            proc = subprocess.run(
                self.command(system),
                input=prompt,  # via stdin: no argv length limits
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=self.workdir,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ProviderError(f"claude CLI failed on {step}: {e}") from e
        if proc.returncode != 0:
            raise ProviderError(f"claude CLI exit {proc.returncode}: {proc.stderr[-500:]}")
        return parse_envelope(proc.stdout, fallback_model=self.model)


def parse_envelope(stdout: str, fallback_model: str = "") -> Completion:
    try:
        env = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise ProviderError(f"claude CLI returned non-JSON: {stdout[:300]}") from e
    if env.get("is_error") or env.get("subtype") != "success":
        raise ProviderError(f"claude CLI error: {env.get('result') or env.get('subtype')}")
    usage = env.get("usage") or {}
    models = list((env.get("modelUsage") or {}).keys())
    return Completion(
        text=env.get("result", ""),
        model=models[0] if models else fallback_model,
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        cache_read_tokens=int(usage.get("cache_read_input_tokens", 0)),
        cache_creation_tokens=int(usage.get("cache_creation_input_tokens", 0)),
        cost_usd=float(env.get("total_cost_usd", 0.0)),
        raw=env,
    )
