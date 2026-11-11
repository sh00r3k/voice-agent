"""Run the golden long-call scenarios: python -m apps.eval.golden [options]

    --agent claude|oracle|recency   claude = Claude Code CLI (subscription), others are offline
    --model claude-opus-5-5
    --scenarios data/golden/drift   --only id1,id2   --strategies naive,append_only_folding
    --workers 6                     conversations run in parallel, turns within one in order
    --out out/golden

Writes <out>/<label>/results.json (every turn, reply and usage) and report.md.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from apps.eval.claude_agent import ClaudeCodeAgent
from core.sim.golden import (
    STRATEGIES,
    Agent,
    Ruling,
    Scenario,
    adjudicate,
    as_json,
    load_conversations,
    load_scenarios,
    markdown,
    rescore,
    run_all,
    summarize,
)
from core.sim.golden.agents import oracle_agent, recency_agent


def _rescore(run: Path, scenarios: list[Scenario], adjudication: Path | None) -> int:
    """Score stored replies again; with hand rulings, report.md is the adjudicated view and
    report_scorer.md the scorer's own."""
    data = json.loads((run / "results.json").read_text("utf-8"))
    conversations = load_conversations(data["conversations"])
    rescore(conversations, scenarios)
    if adjudication is not None:
        scorer = markdown(summarize(conversations), conversations, f"{run.name} (scorer only)")
        (run / "report_scorer.md").write_text(scorer, "utf-8")
        raw = yaml.safe_load(adjudication.read_text("utf-8"))
        problems = adjudicate(conversations, [Ruling(**r) for r in raw])
        if problems:
            print("adjudication does not match the run:", *problems, sep="\n  ")
            return 1
    summary = summarize(conversations)
    data.update(summary=summary, conversations=as_json(conversations))
    (run / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    label = f"{run.name} ({'adjudicated' if adjudication else 'rescored'})"
    report = markdown(summary, conversations, label)
    (run / "report.md").write_text(report, "utf-8")
    print(report.split("## Failed checks")[0])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="golden long-call drift run")
    parser.add_argument("--agent", choices=("claude", "oracle", "recency"), default="recency")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--scenarios", type=Path, default=Path("data/golden/drift"))
    parser.add_argument("--only", default="")
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=0, help="cut every scenario (smoke runs)")
    parser.add_argument("--out", type=Path, default=Path("out/golden"))
    parser.add_argument("--rescore", type=Path, help="a run directory: score its replies again")
    parser.add_argument("--adjudication", type=Path, help="with --rescore: hand rulings (YAML)")
    args = parser.parse_args(argv)
    if args.adjudication is not None and args.rescore is None:
        parser.error("--adjudication needs --rescore")
    if args.rescore is not None:
        return _rescore(args.rescore, load_scenarios(args.scenarios), args.adjudication)

    scenarios = load_scenarios(args.scenarios)
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s.id in wanted]
    if args.max_turns:
        scenarios = [s.model_copy(update={"turns": s.turns[: args.max_turns]}) for s in scenarios]
    strategies = [s for s in args.strategies.split(",") if s]

    def agent_for() -> Agent:
        if args.agent == "claude":
            return ClaudeCodeAgent(args.model)
        return oracle_agent if args.agent == "oracle" else recency_agent

    conversations = run_all(scenarios, strategies, agent_for, workers=args.workers)
    model = args.model if args.agent == "claude" else args.agent
    label = f"{datetime.now(UTC):%Y%m%d-%H%M}-{model}"
    out = args.out / label
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(conversations)
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "conversations": as_json(conversations)},
                   ensure_ascii=False, indent=1), "utf-8",
    )  # fmt: skip
    report = markdown(summary, conversations, f"{model}, {len(scenarios)} scenarios")
    (out / "report.md").write_text(report, "utf-8")
    print(report.split("## Failed checks")[0])
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
