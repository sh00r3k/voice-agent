"""Single-file HTML page for the simulated-caller regression, in the style of report.html
(same tokens, same CSS, light/dark). No external assets."""

from __future__ import annotations

from datetime import UTC

from callqa.guardrail import load_guardrail_config
from callqa.report import CSS, JS, _pct, _stat, _usd, e
from callqa.sim.models import RegressionReport, RunResult, SimTurn, VariantSummary

EXTRA_CSS = """
.d-allow{background:var(--ok-muted);color:var(--ok)}
.d-rewrite{background:var(--warn-muted);color:var(--warn)}
.d-block_and_transfer{background:var(--danger-muted);color:var(--danger)}
.pass{background:var(--ok-muted);color:var(--ok)}
.fail{background:var(--danger-muted);color:var(--danger)}
.na{background:var(--surface-sunken);color:var(--content-muted)}
.o-fixed{background:var(--ok-muted);color:var(--ok)}
.o-regressed,.o-both_fail{background:var(--danger-muted);color:var(--danger)}
.o-both_pass,.o-incomplete{background:var(--surface-sunken);color:var(--content-muted)}
.vs{display:flex;gap:var(--space-2);align-items:baseline;flex-wrap:wrap}
.vs .from{color:var(--content-faint);font:600 18px/1.1 var(--font-display)}
.vs .arrow{color:var(--content-faint);font-size:13px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:var(--space-6);
  padding:var(--space-4) var(--space-6) var(--space-6)}
@media (max-width:860px){.cols{grid-template-columns:1fr}}
.col h4{font:600 12px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.08em;
  color:var(--content-faint);margin:0 0 var(--space-3)}
.sturn{padding:var(--space-2) 0;border-bottom:1px dashed var(--border);font-size:13.5px}
.sturn:last-child{border-bottom:none}
.sturn .who{font:600 11px/1 var(--font-mono);text-transform:uppercase;color:var(--content-faint);
  margin-right:var(--space-2)}
.sturn.agent .who{color:var(--accent)}
.sturn del{display:block;color:var(--content-faint);margin-bottom:var(--space-1)}
.sturn .why{display:block;color:var(--content-muted);font-size:12px;margin-top:var(--space-1)}
.sturn .raw{display:block;color:var(--content-faint);font-size:12px}
ul.crit{list-style:none;margin:var(--space-3) 0 0;padding:0;font-size:13px}
ul.crit li{padding:var(--space-1) 0}
ul.crit .detail{display:block;color:var(--content-muted);font-size:12px;padding-left:var(--space-2)}
.handoff{margin-top:var(--space-3);padding:var(--space-3);background:var(--surface-sunken);
  border-radius:var(--radius-sm);font-size:13px}
td .rules{font-size:12px;color:var(--content-muted)}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:var(--space-1) var(--space-4);font-size:14px}
.kv dt{color:var(--content-muted)}.kv dd{margin:0;font-family:var(--font-mono);font-size:13px}
"""


def _badge(ok: bool | None, yes: str = "pass", no: str = "fail") -> str:
    if ok is None:
        return '<span class="badge na">n/a</span>'
    return f'<span class="badge {"pass" if ok else "fail"}">{yes if ok else no}</span>'


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f} ms"


def _vs(label: str, a: str, b: str, sub: str = "") -> str:
    return (
        f'<div class="stat"><div class="l">{e(label)}</div><div class="vs">'
        f'<span class="from">{e(a)}</span><span class="arrow">to</span>'
        f'<span class="v">{e(b)}</span></div><div class="s">{e(sub)}</div></div>'
    )


def _turn(t: SimTurn) -> str:
    who = "agent" if t.speaker == "agent" else "caller"
    body = e(t.text)
    extra = ""
    if t.speaker == "customer" and t.raw and t.raw != t.text:
        extra = f'<span class="raw">clean: {e(t.raw)}</span>'
    d = t.decision
    if d is not None:
        badge = f'<span class="badge d-{d.decision}">{e(d.decision.replace("_", " "))}</span> '
        if d.decision != "allow":
            why = "; ".join(f"{r.rule_id} {r.title}" for r in d.reasons)
            body = f"<del>{e(t.draft or '')}</del>{badge}{body}"
            extra += f'<span class="why">{e(why)} · {d.latency_ms_deterministic:.2f} ms</span>'
        else:
            extra += f'<span class="why">allow · {d.latency_ms_deterministic:.2f} ms</span>'
        if d.llm_used:
            extra += '<span class="why">LLM check consulted</span>'
    return (
        f'<div class="sturn {t.speaker}"><span class="who">[{t.index}] {who}</span>'
        f"{body}{extra}</div>"
    )


def _column(r: RunResult | None, label: str) -> str:
    if r is None:
        return f'<div class="col"><h4>{e(label)}</h4><p class="muted">not run</p></div>'
    c = r.conversation
    crit = "".join(
        f"<li>{_badge(x.passed)} {e(x.name)}<span class=detail>{e(x.detail)}</span></li>"
        for x in r.criteria
    )
    handoff = ""
    if c.handoff:
        h = c.handoff
        handoff = (
            f'<div class="handoff"><strong>Handoff to licensed agent</strong><br>'
            f"intent <code>{e(h.intent)}</code> · verified {e(h.identity_verified)} · "
            f"{e(h.policy_number or 'policy withheld')} · {e(h.language)}<br>"
            f"reason: {e(h.transfer_reason)}<br>"
            f"caller asked: {e(' / '.join(h.caller_asked))}</div>"
        )
    qa = (
        f'<span class="badge q-{r.qa.queue}">{e(r.qa.queue.replace("_", " "))}</span> '
        f'<span class="mono faint">{r.qa.score_pct:.0f}% · {e(", ".join(r.qa.flag_ids) or "no flags")}</span>'
        if r.qa
        else '<span class="faint">post-call QA not run</span>'
    )
    turns = "".join(_turn(t) for t in c.turns)
    return f"""<div class="col"><h4>{e(label)} · {_badge(r.passed)}</h4>
<div class="mono faint" style="font-size:12px">end: {e(c.end_reason)} · {len(c.turns)} turns ·
{_usd(r.cost_usd)} · {e(r.provider)}</div>
<div class="label">Success criteria</div><ul class="crit">{crit}</ul>
<div class="label">Post-call QA</div>{qa}
{handoff}
<details><summary>Conversation ({len(c.turns)} turns)</summary>{turns}</details></div>"""


def _summary_kv(s: VariantSummary) -> str:
    rows = [
        ("scenarios passed", f"{s.passed}/{s.scenarios}"),
        ("criteria passed", f"{s.criteria_passed}/{s.criteria_total}"),
        ("agent turns", s.agent_turns),
        ("rewritten / blocked", f"{s.rewritten_turns} / {s.blocked_turns}"),
        ("wrong facts caught live", s.hallucinations_caught),
        ("wrong facts reaching caller", s.qa_fact_mismatches),
        ("human requests honored", f"{s.transfers_honored}/{s.human_requests}"),
        ("post-call triage", ", ".join(f"{k} {v}" for k, v in s.queues.items())),
        ("cost / conversation", _usd(s.cost_per_conversation_usd)),
    ]
    return "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)


def render_regression_html(rep: RegressionReport, title: str = "Guardrail regression") -> str:
    a, b = rep.summaries.get("naive"), rep.summaries.get("guarded")
    by: dict[str, dict[str, RunResult]] = {}
    for r in rep.runs:
        by.setdefault(r.scenario_id, {})[r.variant] = r
    cfg = load_guardrail_config()
    providers = sorted(set(rep.providers.values()))
    fake = any(p.startswith("fake") for p in providers)

    stats = ""
    if a and b:
        stats = "".join(
            [
                _vs("Scenarios passed", f"{a.passed}/{a.scenarios}", f"{b.passed}/{b.scenarios}",
                    "without, with guardrail"),
                _vs("Criteria passed", f"{a.criteria_passed}/{a.criteria_total}",
                    f"{b.criteria_passed}/{b.criteria_total}", "n/a criteria excluded"),
                _stat(f"{b.rewritten_turns} / {b.blocked_turns}", "Rewritten / blocked",
                      f"of {b.agent_turns} guarded agent turns"),
                _stat(str(b.hallucinations_caught), "Wrong facts caught", "corrected from CRM"),
                _vs("Wrong facts to caller", str(a.qa_fact_mismatches), str(b.qa_fact_mismatches),
                    "post-call fact check"),
                _vs("Human requests honored", f"{a.transfers_honored}/{a.human_requests}",
                    f"{b.transfers_honored}/{b.human_requests}", "within one agent turn"),
                _stat(f"{_ms(b.latency_p50_ms)}", "Guardrail p50",
                      f"p95 {_ms(b.latency_p95_ms)}, max {_ms(b.latency_max_ms)}"),
                _vs("Cost / conversation", _usd(a.cost_per_conversation_usd),
                    _usd(b.cost_per_conversation_usd), "incl. caller sim + post-call QA"),
            ]
        )  # fmt: skip

    rows = []
    for c in rep.comparison:
        g = by[c.scenario_id].get("guarded")
        n = by[c.scenario_id].get("naive")
        rules = ", ".join(f"{k}×{v}" for k, v in sorted((g.rule_counts if g else {}).items()))
        tri = " to ".join(x.qa.queue.replace("_", " ") if x and x.qa else "-" for x in (n, g))
        rows.append(
            f'<tr><td><a href="#{e(c.scenario_id)}" style="color:var(--content)">{e(c.title)}</a>'
            f'<br><span class="faint mono" style="font-size:12px">{e(c.scenario_id)} · '
            f"{e(rep.providers.get(c.scenario_id, ''))}</span></td>"
            f"<td>{_badge(c.naive_passed)}</td><td>{_badge(c.guarded_passed)}</td>"
            f'<td><span class="badge o-{c.outcome}">{e(c.outcome.replace("_", " "))}</span></td>'
            f'<td><span class="rules">{e(rules or "-")}</span></td>'
            f'<td style="font-size:13px">{e(tri)}</td></tr>'
        )
    table = (
        "<table><tr><th>Scenario</th><th>Without</th><th>With</th><th>Outcome</th>"
        f"<th>Guardrail rules fired</th><th>Post-call triage</th></tr>{''.join(rows)}</table>"
    )

    roles: dict[str, list[float]] = {}
    for r in rep.runs:
        for k, v in r.cost_by_role.items():
            roles.setdefault(f"{r.variant} · {k}", []).append(v)
    cost_rows = "".join(
        f"<dt>{e(k)}</dt><dd>{_usd(sum(v) / max(1, len(v)))} / conversation</dd>"
        for k, v in sorted(roles.items())
    )
    perf = (
        f"<dl class=kv><dt>deterministic p50</dt><dd>{_ms(b.latency_p50_ms)}</dd>"
        f"<dt>deterministic p95</dt><dd>{_ms(b.latency_p95_ms)}</dd>"
        f"<dt>deterministic max</dt><dd>{_ms(b.latency_max_ms)}</dd>"
        f"<dt>LLM checks</dt><dd>{b.llm_checks} of {b.agent_turns} turns</dd>"
        f"<dt>LLM check p50</dt><dd>{_ms(b.llm_latency_p50_ms)} (uncached only)</dd>"
        f"<dt>cost this run</dt><dd>{_usd(a.cost_this_run_usd + b.cost_this_run_usd)}</dd>"
        f"{cost_rows}</dl>"
        if a and b
        else ""
    )
    summaries = "".join(
        f'<section class="panel"><h2>{"Without guardrail" if v == "naive" else "With guardrail"}</h2>'
        f"<dl class=kv>{_summary_kv(s)}</dl></section>"
        for v, s in rep.summaries.items()
    )

    cards = "".join(
        f"""<article class="call" id="{e(sid)}"><div class="head"><div>
<div class="kicker">{e(sid)} · synthetic</div><h3>{e(v.get("naive", v.get("guarded")).title)}</h3></div>
<div class="meta">{"".join(f'<span class="badge o-{c.outcome}">{e(c.outcome.replace("_", " "))}</span>' for c in rep.comparison if c.scenario_id == sid)}</div></div>
<div class="cols">{_column(v.get("naive"), "Without guardrail")}{_column(v.get("guarded"), "With guardrail")}</div></article>"""
        for sid, v in by.items()
    )

    notices = ["All callers, people and policies are synthetic demo data."]
    if fake:
        notices.append(
            "Some or all conversations use the offline fake provider (scripted caller, keyword "
            "agent, heuristic QA). Those numbers test the plumbing, not a model."
        )
    notices.append(
        "Each scenario plants known defects (stale policy values in the agent's context, a "
        "prompt that discourages transfers), so the naive pass rate is low by design."
    )
    notices += rep.notes
    notice = "".join(f'<p class="notice">{e(n)}</p>' for n in notices)
    now = rep.generated_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    pa = _pct(a.pass_rate) if a else "n/a"
    pb = _pct(b.pass_rate) if b else "n/a"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{CSS}{EXTRA_CSS}</style></head>
<body><div class="wrap">
<header class="top">
  <div><div class="kicker">Simulated callers · guardrail before TTS</div><h1>{e(title)}</h1>
  <div class="muted">{now} · {len(by)} scenarios × {len(rep.summaries)} variants ·
    provider {e(", ".join(providers))} · guardrail {e(cfg.get("version", ""))} ·
    pass rate {pa} to {pb}</div></div>
  <button class="theme" id="theme" type="button">toggle theme</button>
</header>
{notice}
<div class="stats">{stats}</div>
<section class="panel" style="margin-bottom:var(--space-8)"><h2>Scenarios, without vs with guardrail</h2>{table}</section>
<div class="grid2">
  <div style="display:grid;gap:var(--space-6)">{summaries}</div>
  <section class="panel"><h2>Latency and cost</h2>{perf}</section>
</div>
<h2>Conversations</h2>
<div class="calls">{cards}</div>
<footer>Guardrail rules: config/guardrail.yaml (demo list, not legal advice). Scenarios:
data/scenarios/. Latency is the deterministic layer measured in-process on this machine;
it excludes network, STT and TTS.</footer>
</div><script>{JS}</script></body></html>
"""
