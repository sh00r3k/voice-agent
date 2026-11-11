#!/usr/bin/env python3
"""Enforce the core/pack boundary (constitution AR-1, AR-3). Exit 1 on any violation."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The names of industries. Rules that apply to every industry, like "no medical advice"
# (VR-4), are not industry names and stay out of this list.
_INDUSTRY_NAMES = re.compile(
    r"clinic|dental|dentist|beauty|salon|insurance|restaurant|"
    r"клиник|стоматолог|косметолог|салон|страхов|ресторан|автосервис|"
    r"нотариус|юрфирм|адвокат|notary|law_firm",
    re.IGNORECASE,
)
_FORBIDDEN_IN_CORE = ("packs", "apps", "callqa")
_NETWORK = ("httpx", "requests", "aiohttp", "urllib.request", "socket", "smtplib", "websockets")
# Everything the model can influence: side effects from here must go through the gateway.
_GATEWAY_ONLY = ("core/dialog", "core/guardrail", "core/packs", "core/sim")


def _imports(tree: ast.AST) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute | ast.Name)
            and (node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id)
            in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.lineno, node.args[0].value


def _matches(module: str, roots: tuple[str, ...]) -> bool:
    return any(module == root or module.startswith(root + ".") for root in roots)


def check_file(path: Path, root: Path) -> list[str]:
    relative = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8")
    problems = [
        f"{relative}:{number}: industry name in core (AR-1)"
        for number, line in enumerate(text.splitlines(), start=1)
        if _INDUSTRY_NAMES.search(line)
    ]
    if path.suffix != ".py":
        return problems
    for line, module in _imports(ast.parse(text)):
        if _matches(module, _FORBIDDEN_IN_CORE):
            problems.append(f"{relative}:{line}: core imports {module} (AR-1)")
        if relative.startswith(_GATEWAY_ONLY) and _matches(module, _NETWORK):
            problems.append(f"{relative}:{line}: network import {module} outside gateway (AR-3)")
    return problems


def check_tree(root: Path, directories: tuple[str, ...] = ("core",)) -> list[str]:
    problems: list[str] = []
    for directory in directories:
        for suffix in ("py", "sql"):
            for path in sorted(root.glob(f"{directory}/**/*.{suffix}")):
                problems.extend(check_file(path, root))
    return problems


def main() -> int:
    problems = check_tree(ROOT)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
