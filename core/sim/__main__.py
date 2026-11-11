"""`python -m core.sim packs/<id>`: run a pack's regression, exit 1 when it is red."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from core.packs.loader import load_pack
from core.sim.runner import run_regression


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m core.sim packs/<id>", file=sys.stderr)
        return 2
    report = asyncio.run(run_regression(load_pack(Path(argv[0]))))
    for result in report.results:
        print(f"{'ok  ' if result.passed else 'FAIL'} {result.scenario_id}")
        for failure in result.failures:
            print(f"     {failure}")
    print(f"{report.pack_id} {report.version}: {'green' if report.passed else 'RED'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
