"""Lint gate for the console front end (no color literals outside the tokens file)."""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).parent.parent / "apps" / "console" / "web"
TOKENS = "tokens.css"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla|oklch)\(")
FEATURE_SUFFIXES = {".css", ".js", ".html"}


def _feature_files() -> list[Path]:
    return [p for p in WEB.iterdir() if p.suffix in FEATURE_SUFFIXES and p.name != TOKENS]


def test_gate_covers_real_files() -> None:
    assert {p.name for p in _feature_files()} >= {"app.css", "app.js", "index.html"}


def test_no_color_literals_outside_tokens() -> None:
    hits = [
        f"{path.name}:{number}"
        for path in _feature_files()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if LITERAL.search(line)
    ]
    assert hits == []


def test_gate_detects_a_literal() -> None:
    assert LITERAL.search("color: #e5484d;")
    assert LITERAL.search("color: rgb(1, 2, 3);")


def test_every_used_token_is_defined() -> None:
    defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", (WEB / TOKENS).read_text(encoding="utf-8")))
    used = set(re.findall(r"var\((--[a-z0-9-]+)", (WEB / "app.css").read_text(encoding="utf-8")))
    assert used and used <= defined


def test_no_dynamic_html_sink_in_script() -> None:
    script = (WEB / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
