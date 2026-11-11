"""CLI gate: ``python -m core.qa.regression --agent module:factory [--scenarios DIR]``.

Exit code 0 means every scenario passed. Anything else must stop the deployment (WR-3).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from core.qa.feedback import ScenarioRejected
from core.qa.regression.models import AgentFactory
from core.qa.regression.runner import load_scenarios, run_regression
from core.qa.regression.scenarios import BUILTIN_SCENARIOS

EXIT_RED = 1
EXIT_REJECTED = 2


def _load_factory(spec: str) -> AgentFactory:
    module_name, _, attribute = spec.partition(":")
    factory: AgentFactory = getattr(importlib.import_module(module_name), attribute)
    return factory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="core.qa.regression")
    parser.add_argument("--agent", required=True, help="module:factory of the agent under test")
    parser.add_argument("--scenarios", type=Path, help="extra scenario directory")
    args = parser.parse_args(argv)

    scenarios = list(BUILTIN_SCENARIOS)
    if args.scenarios is not None:
        try:
            scenarios += load_scenarios(args.scenarios)
        except ScenarioRejected as error:
            print(f"REJECTED {error}", file=sys.stderr)
            return EXIT_REJECTED
    results = run_regression(scenarios, _load_factory(args.agent))
    for result in results:
        print(f"{'PASS' if result.passed else 'FAIL'} {result.scenario_id}")
        for failure in result.failures:
            print(f"  {failure}")
    return 0 if all(result.passed for result in results) else EXIT_RED


if __name__ == "__main__":
    raise SystemExit(main())
