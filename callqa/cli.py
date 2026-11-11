"""CLI: python -m callqa analyze | report | simulate (see --help of each)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from callqa.config import MockCRM
from callqa.pipeline import Pipeline
from callqa.providers import DiskCache, get_provider
from callqa.report import metrics, render_html
from callqa.schemas import CallResult, CallTranscript


def _write(results: list[CallResult], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "calls").mkdir(exist_ok=True)
    for r in results:
        (out / "calls" / f"{r.call_id}.json").write_text(r.model_dump_json(indent=2))
    m = metrics(results)
    (out / "summary.json").write_text(json.dumps(m, indent=2, default=str))
    report = out / "report.html"
    report.write_text(render_html(results))
    return report


def load_results(out: Path) -> list[CallResult]:
    return [
        CallResult.model_validate_json(p.read_text())
        for p in sorted((out / "calls").glob("*.json"))
    ]


def cmd_analyze(args: argparse.Namespace) -> int:
    calls = [CallTranscript.model_validate_json(Path(p).read_text()) for p in args.files]
    crm = MockCRM(Path(args.crm)) if args.crm else MockCRM()
    pipe = Pipeline(
        get_provider(args.provider),
        crm=crm,
        cache=None if args.no_cache else DiskCache(args.cache_dir),
    )
    results = []
    for c in calls:
        try:
            r = pipe.analyze(c)
        except Exception as ex:  # keep going: one bad call must not sink the batch
            print(f"  {c.call_id:<36} FAILED: {ex}", file=sys.stderr)
            continue
        results.append(r)
        print(
            f"  {r.call_id:<36} {r.triage.queue:<13} {r.score_pct:5.1f}%  "
            f"flags={len(r.flags):<2} ${r.cost_total_usd:.4f}"
            f"{' (cached)' if r.cost.run_cost_usd == 0 and r.cost_total_usd else ''}"
        )
    report = _write(results, Path(args.out))
    m = metrics(results)
    print(
        f"\n{m['calls']} calls · auto-pass {100 * m['auto_pass_share']:.0f}% · "
        f"queues {m['queues']} · cost/call ${m['cost_per_call_usd']:.4f} "
        f"(this run ${m['cost_this_run_usd']:.4f})"
    )
    print(f"report: {report.resolve()}")
    return 0 if len(results) == len(calls) else 1


def cmd_report(args: argparse.Namespace) -> int:
    out = Path(args.out)
    results = load_results(out)
    (out / "report.html").write_text(render_html(results))
    print(f"report: {(out / 'report.html').resolve()} ({len(results)} calls)")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    from callqa.guardrail import Guardrail
    from callqa.providers import FakeProvider
    from callqa.sim.report import render_regression_html
    from callqa.sim.runner import SimEnv, run_suite
    from callqa.sim.scenarios import load_scenarios

    scenarios = load_scenarios(sorted(args.files))
    crm = MockCRM(Path(args.crm)) if args.crm else MockCRM()
    cache = None if args.no_cache else DiskCache(args.cache_dir)

    def env(provider) -> SimEnv:
        g = Guardrail(provider=provider, cache=cache, llm_enabled=not args.no_guardrail_llm)
        pipe = None if args.no_qa else Pipeline(provider, crm=crm, cache=cache)
        return SimEnv(provider=provider, cache=cache, guardrail=g, crm=crm, pipeline=pipe)

    main_env = env(get_provider(args.provider))
    subset = {s.strip() for s in (args.real_subset or "").split(",") if s.strip()}
    fake_env = env(FakeProvider()) if subset else main_env
    unknown = subset - {s.id for s in scenarios}
    if unknown:
        print(f"unknown scenario ids in --real-subset: {sorted(unknown)}", file=sys.stderr)
        return 2
    notes = []
    if subset and main_env.provider.name != "fake":
        notes.append(
            f"Real LLM ({main_env.label}) for {len(subset)} scenarios: "
            f"{', '.join(sorted(subset))}. The others ran on the offline fake provider."
        )
    variants = tuple(v.strip() for v in args.variants.split(","))
    if not variants or not set(variants) <= {"naive", "guarded"}:
        print("--variants takes naive, guarded or both", file=sys.stderr)
        return 2
    report, qa = run_suite(
        scenarios,
        lambda s: main_env if not subset or s.id in subset else fake_env,
        variants=variants,  # type: ignore[arg-type]
        workers=args.workers,
        max_turns=args.max_turns,
        notes=notes,
    )
    out = Path(args.out)
    (out / "sim").mkdir(parents=True, exist_ok=True)
    for key, res in qa.items():
        (out / "sim" / f"{key}.json").write_text(res.model_dump_json(indent=2))
    (out / "regression.json").write_text(report.model_dump_json(indent=2))
    html = out / "regression.html"
    html.write_text(render_regression_html(report))

    print(f"{'scenario':<22} {'variant':<8} {'result':<6} {'end':<12} rw  bl  facts  queue")
    for r in report.runs:
        print(
            f"{r.scenario_id:<22} {r.variant:<8} {'PASS' if r.passed else 'fail':<6} "
            f"{r.conversation.end_reason:<12} {r.rewritten_turns:<3} {r.blocked_turns:<3} "
            f"{r.hallucinations_caught:<6} {r.qa.queue if r.qa else '-'}"
        )
    print()
    for v, s in report.summaries.items():
        print(
            f"{v:<8} passed {s.passed}/{s.scenarios} · criteria {s.criteria_passed}/"
            f"{s.criteria_total} · rewritten {s.rewritten_turns} · blocked {s.blocked_turns} · "
            f"facts caught {s.hallucinations_caught} · wrong facts to caller "
            f"{s.qa_fact_mismatches} · human honored {s.transfers_honored}/{s.human_requests} · "
            f"p50 {s.latency_p50_ms} ms p95 {s.latency_p95_ms} ms · "
            f"cost/conv ${s.cost_per_conversation_usd:.4f} (this run ${s.cost_this_run_usd:.4f})"
        )
    print(f"report: {html.resolve()}")
    return 0 if all(r.conversation.end_reason != "error" for r in report.runs) else 1


def cmd_voice(args: argparse.Namespace) -> int:
    import os

    if args.provider:
        os.environ["CALLQA_PROVIDER"] = args.provider
    from callqa.voice.server import run

    run(host=args.host, port=args.port, warm=not args.no_warm)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(prog="callqa", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze transcript JSON files")
    a.add_argument("files", nargs="+")
    a.add_argument("--out", default="out")
    a.add_argument("--provider", default=None, help="claude | openai | fake (env CALLQA_PROVIDER)")
    a.add_argument("--crm", default=None, help="mock CRM JSON (default data/crm/policies.json)")
    a.add_argument("--cache-dir", default=None)
    a.add_argument("--no-cache", action="store_true")
    a.set_defaults(fn=cmd_analyze)

    r = sub.add_parser("report", help="rebuild report.html from out/calls/*.json")
    r.add_argument("--out", default="out")
    r.set_defaults(fn=cmd_report)

    s = sub.add_parser("simulate", help="simulated-caller regression, with vs without guardrail")
    s.add_argument("files", nargs="+", help="scenario YAML files")
    s.add_argument("--out", default="out")
    s.add_argument("--provider", default=None, help="claude | openai | fake (env CALLQA_PROVIDER)")
    s.add_argument(
        "--real-subset",
        default=None,
        help="comma-separated scenario ids that use --provider; the rest use the fake provider",
    )
    s.add_argument("--variants", default="naive,guarded")
    s.add_argument("--max-turns", type=int, default=None, help="override scenario max_turns")
    s.add_argument("--workers", type=int, default=4, help="conversations in parallel")
    s.add_argument("--no-qa", action="store_true", help="skip the post-call QA pipeline")
    s.add_argument("--no-guardrail-llm", action="store_true", help="deterministic layer only")
    s.add_argument("--crm", default=None)
    s.add_argument("--cache-dir", default=None)
    s.add_argument("--no-cache", action="store_true")
    s.set_defaults(fn=cmd_simulate)

    v = sub.add_parser("voice", help="live voice demo: mic -> STT -> agent -> guardrail -> TTS")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--provider", default=None, help="claude | openai | fake (env CALLQA_PROVIDER)")
    v.add_argument("--no-warm", action="store_true", help="load speech models on first use")
    v.set_defaults(fn=cmd_voice)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
