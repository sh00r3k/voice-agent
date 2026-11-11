"""Aggregate metrics + a single-file static HTML report (inline CSS, no external assets)."""

from __future__ import annotations

import html
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from callqa.config import Settings, load_settings
from callqa.schemas import CallResult

QUEUE_ORDER = {"urgent": 0, "human_review": 1, "auto_pass": 2}
QUEUE_LABEL = {"urgent": "Urgent", "human_review": "Human review", "auto_pass": "Auto-pass"}


def metrics(results: list[CallResult]) -> dict[str, Any]:
    n = len(results) or 1
    q = Counter(r.triage.queue for r in results)
    checked = sum(len(r.fact_check.checked) for r in results)
    mism = sum(len(r.fact_check.mismatches) for r in results)
    labeled = [r for r in results if r.expected_triage]
    agree = sum(r.expected_triage == r.triage.queue for r in labeled)
    codes = Counter(c for r in results for c in r.error_codes)
    cost = [r.cost_total_usd for r in results]
    run_cost = sum(r.cost.run_cost_usd for r in results)
    return {
        "calls": len(results),
        "queues": {k: q.get(k, 0) for k in QUEUE_ORDER},
        "auto_pass_share": q.get("auto_pass", 0) / n,
        "hallucination_call_rate": sum(bool(r.fact_check.mismatches) for r in results) / n,
        "claims_checked": checked,
        "claims_mismatched": mism,
        "hallucination_claim_rate": (mism / checked) if checked else 0.0,
        "triage_agreement": (agree / len(labeled)) if labeled else None,
        "labeled_calls": len(labeled),
        "top_error_codes": codes.most_common(8),
        "avg_score_pct": sum(r.score_pct for r in results) / n,
        "cost_per_call_usd": sum(cost) / n,
        "cost_total_usd": sum(cost),
        "cost_this_run_usd": run_cost,
        "tokens_total": sum(r.tokens_total for r in results),
        "llm_calls": sum(len(r.cost.llm_calls) for r in results),
        "providers": sorted({r.provider for r in results}),
    }


# --------------------------------------------------------------------------- HTML

CSS = """
:root{
  --surface:#f6f3ec;--surface-raised:#fffdf8;--surface-sunken:#ece7dc;
  --content:#1d1b17;--content-muted:#5d574c;--content-faint:#8b8476;
  --border:#d9d2c3;--border-strong:#b9b09c;
  --accent:#0f6a62;--accent-muted:#d6ebe7;
  --ok:#2f7a3a;--ok-muted:#dcefd9;--warn:#9a6400;--warn-muted:#f7e7c4;
  --danger:#b3261e;--danger-muted:#f8d8d4;--focus-ring:#0f6a62;
  --font-display:"Iowan Old Style","Charter","Palatino Linotype","Book Antiqua",Georgia,serif;
  --font-body:"Source Sans 3","Segoe UI",system-ui,-apple-system,sans-serif;
  --font-mono:"JetBrains Mono","IBM Plex Mono",ui-monospace,"SFMono-Regular",Menlo,monospace;
  --space-1:4px;--space-2:8px;--space-3:12px;--space-4:16px;--space-6:24px;--space-8:32px;
  --space-12:48px;--radius-sm:3px;--radius-md:6px;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --surface:#141412;--surface-raised:#1c1c19;--surface-sunken:#0e0e0c;
  --content:#ece8df;--content-muted:#b0a999;--content-faint:#7d776b;
  --border:#2e2d29;--border-strong:#47453f;--accent:#5cc4b6;--accent-muted:#173a36;
  --ok:#7fcf88;--ok-muted:#1d3321;--warn:#e7b555;--warn-muted:#3a2c10;
  --danger:#ff8a80;--danger-muted:#3d1714;--focus-ring:#5cc4b6;}}
:root[data-theme="dark"]{
  --surface:#141412;--surface-raised:#1c1c19;--surface-sunken:#0e0e0c;
  --content:#ece8df;--content-muted:#b0a999;--content-faint:#7d776b;
  --border:#2e2d29;--border-strong:#47453f;--accent:#5cc4b6;--accent-muted:#173a36;
  --ok:#7fcf88;--ok-muted:#1d3321;--warn:#e7b555;--warn-muted:#3a2c10;
  --danger:#ff8a80;--danger-muted:#3d1714;--focus-ring:#5cc4b6;}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--content);font:15px/1.55 var(--font-body)}
.wrap{max-width:1180px;margin:0 auto;padding:var(--space-8) var(--space-4) var(--space-12)}
h1,h2,h3{font-family:var(--font-display);font-weight:600;letter-spacing:-.01em;margin:0}
h1{font-size:34px;line-height:1.15}
h2{font-size:22px;margin-bottom:var(--space-4)}
h3{font-size:18px}
.mono,code,td.num{font-family:var(--font-mono);font-size:13px}
.muted{color:var(--content-muted)}.faint{color:var(--content-faint)}
header.top{display:flex;justify-content:space-between;align-items:flex-end;gap:var(--space-4);
  border-bottom:2px solid var(--content);padding-bottom:var(--space-4);flex-wrap:wrap}
.kicker{font:600 12px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.12em;
  color:var(--accent);margin-bottom:var(--space-2)}
.notice{margin:var(--space-4) 0 0;padding:var(--space-2) var(--space-3);
  background:var(--warn-muted);color:var(--content);border-radius:var(--radius-sm);font-size:13px}
button.theme{font:12px var(--font-mono);background:none;color:var(--content-muted);
  border:1px solid var(--border-strong);border-radius:var(--radius-sm);padding:var(--space-1) var(--space-2);
  cursor:pointer}
button.theme:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid var(--focus-ring);
  outline-offset:2px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  border-bottom:1px solid var(--border);margin-bottom:var(--space-8)}
.stat{padding:var(--space-4) var(--space-4) var(--space-4) 0;border-right:1px solid var(--border)}
.stat:last-child{border-right:none}
.stat .v{font:600 28px/1.1 var(--font-display)}
.stat .l{font-size:12px;color:var(--content-muted);text-transform:uppercase;letter-spacing:.06em}
.stat .s{font-size:12px;color:var(--content-faint);font-family:var(--font-mono)}
.grid2{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:var(--space-8);
  margin-bottom:var(--space-12)}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
section.panel{background:var(--surface-raised);border:1px solid var(--border);
  border-radius:var(--radius-md);padding:var(--space-6)}
table{width:100%;border-collapse:collapse}
th{text-align:left;font:600 11px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.08em;
  color:var(--content-faint);padding:var(--space-2);border-bottom:1px solid var(--border-strong)}
td{padding:var(--space-2);border-bottom:1px solid var(--border);vertical-align:top}
tr:last-child td{border-bottom:none}
.badge{display:inline-block;font:600 11px/1 var(--font-mono);text-transform:uppercase;
  letter-spacing:.06em;padding:var(--space-1) var(--space-2);border-radius:var(--radius-sm);white-space:nowrap}
.q-urgent,.sev-critical,.v-mismatch{background:var(--danger-muted);color:var(--danger)}
.q-human_review,.sev-high,.v-unverifiable{background:var(--warn-muted);color:var(--warn)}
.q-auto_pass,.v-match{background:var(--ok-muted);color:var(--ok)}
.sev-medium,.sev-low{background:var(--surface-sunken);color:var(--content-muted)}
.bars{display:flex;flex-direction:column;gap:var(--space-3)}
.bar{display:grid;grid-template-columns:64px 1fr 28px;gap:var(--space-2);align-items:center;font-size:13px}
.bar .track{height:8px;background:var(--surface-sunken);border-radius:var(--radius-sm);overflow:hidden}
.bar .fill{height:100%;background:var(--accent)}
.bar .t{grid-column:2/4;font-size:12px;color:var(--content-faint);margin-top:-6px}
.calls{display:flex;flex-direction:column;gap:var(--space-6)}
article.call{background:var(--surface-raised);border:1px solid var(--border);border-radius:var(--radius-md)}
article.call>.head{display:flex;gap:var(--space-4);justify-content:space-between;align-items:flex-start;
  padding:var(--space-4) var(--space-6);border-bottom:1px solid var(--border);flex-wrap:wrap}
article.call .body{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:var(--space-6);
  padding:var(--space-4) var(--space-6) var(--space-6)}
@media (max-width:860px){article.call .body{grid-template-columns:1fr}}
.score{font:600 26px/1 var(--font-display)}
.meta{display:flex;gap:var(--space-4);align-items:center;flex-wrap:wrap}
.label{font:600 11px/1 var(--font-mono);text-transform:uppercase;letter-spacing:.08em;
  color:var(--content-faint);margin:var(--space-4) 0 var(--space-2)}
.label:first-child{margin-top:0}
.stage{display:grid;grid-template-columns:150px 1fr 48px;gap:var(--space-2);align-items:center;font-size:13px;
  margin-bottom:var(--space-1)}
.stage .track{height:6px;background:var(--surface-sunken);border-radius:var(--radius-sm);overflow:hidden}
.stage .fill{height:100%;background:var(--accent)}
.stage .fill.lo{background:var(--danger)}.stage .fill.mid{background:var(--warn)}
ul.flags{list-style:none;margin:0;padding:0}
ul.flags li{padding:var(--space-2) 0;border-bottom:1px dashed var(--border);font-size:14px}
ul.flags li:last-child{border-bottom:none}
.ev{display:block;color:var(--content-muted);font-size:13px;margin-top:var(--space-1)}
.reasons{margin:var(--space-2) 0 0;padding-left:var(--space-4);font-size:13px;color:var(--content-muted)}
details{margin-top:var(--space-4)}
summary{cursor:pointer;font:600 12px var(--font-mono);color:var(--accent)}
.turn{display:grid;grid-template-columns:52px 76px 1fr;gap:var(--space-2);font-size:13.5px;
  padding:var(--space-1) var(--space-2);border-radius:var(--radius-sm)}
.turn.flagged{background:var(--danger-muted)}
.turn .sp{font:600 11px/1.9 var(--font-mono);text-transform:uppercase;color:var(--content-faint)}
.turn.agent .sp{color:var(--accent)}
.expect{font-size:12px;font-family:var(--font-mono)}
.expect.miss{color:var(--danger)}
footer{margin-top:var(--space-12);padding-top:var(--space-4);border-top:1px solid var(--border);
  font-size:13px;color:var(--content-faint)}
.empty{padding:var(--space-8);text-align:center;color:var(--content-muted)}
"""

JS = """
(function(){var b=document.getElementById('theme');if(!b)return;
b.addEventListener('click',function(){var r=document.documentElement;
var dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
r.dataset.theme=dark?'light':'dark';});})();
"""


def e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _usd(x: float) -> str:
    return f"${x:.4f}" if x < 1 else f"${x:.2f}"


def _stat(value: str, label: str, sub: str = "") -> str:
    return (
        f'<div class="stat"><div class="l">{e(label)}</div><div class="v">{e(value)}</div>'
        f'<div class="s">{e(sub)}</div></div>'
    )


def _stage_row(s: Any) -> str:
    ratio = s.score / s.max_score
    cls = "lo" if ratio < 0.5 else "mid" if ratio < 0.85 else ""
    codes = " ".join(s.error_codes)
    return (
        f'<div class="stage" title="{e(s.rationale)}"><span>{e(s.stage.replace("_", " "))}'
        f"{' <span class=mono>' + e(codes) + '</span>' if codes else ''}</span>"
        f'<div class="track"><div class="fill {cls}" style="width:{100 * ratio:.0f}%"></div></div>'
        f'<span class="mono">{s.score}/{s.max_score}</span></div>'
    )


def _call_card(r: CallResult, settings: Settings) -> str:
    t = r.triage
    scen = r.transcript.labels.scenario if r.transcript.labels else ""
    expect = ""
    if r.expected_triage:
        ok = r.expected_triage == t.queue
        expect = (
            f'<span class="expect {"" if ok else "miss"}">label: '
            f"{e(QUEUE_LABEL[r.expected_triage])} {'(match)' if ok else '(MISS)'}</span>"
        )
    flagged_turns = {f.turn_index for f in r.flags if f.turn_index is not None}

    flags = (
        "".join(
            f'<li><span class="badge sev-{f.severity}">{e(f.severity)}</span> '
            f"<strong>{e(f.id)}</strong> {e(f.title)}"
            f"{' <code>' + e(f.error_code) + '</code>' if f.error_code else ''}"
            f"{' <span class=faint>turn ' + str(f.turn_index) + '</span>' if f.turn_index is not None else ''}"
            f'<span class="ev">{e(f.evidence)}</span></li>'
            for f in r.flags
        )
        or '<li class="muted">No flags.</li>'
    )

    fc_rows = "".join(
        f'<tr><td class="num">{c.claim.turn_index}</td><td>{e(c.claim.field)}'
        f"{'<br><span class=faint>' + e(c.claim.coverage_name) + '</span>' if c.claim.coverage_name else ''}"
        f"</td><td>{e(c.claim.value)}</td><td>{e(c.crm_value or '-')}</td>"
        f'<td><span class="badge v-{c.verdict}">{e(c.verdict)}</span></td></tr>'
        for c in r.fact_check.checked
    )
    fc = (
        (
            f"<table><tr><th>Turn</th><th>Field</th><th>Agent said</th><th>CRM</th><th></th></tr>"
            f"{fc_rows}</table>"
        )
        if fc_rows
        else '<p class="muted">No policy facts stated.</p>'
    )

    corr = "".join(
        f"<li><code>{e(c.stage)}</code> to {c.corrected_score}"
        f"{' +' + e(', '.join(c.add_error_codes)) if c.add_error_codes else ''}"
        f"{' -' + e(', '.join(c.remove_error_codes)) if c.remove_error_codes else ''}"
        f'<span class="ev">{e(c.reason)}</span></li>'
        for c in r.critic.corrections
    )
    turns = "".join(
        f'<div class="turn {x.speaker}{" flagged" if x.index in flagged_turns else ""}">'
        f'<span class="mono faint">[{x.index}] {int(x.start) // 60:02d}:{int(x.start) % 60:02d}</span>'
        f'<span class="sp">{e(x.speaker)}</span><span>{e(x.text)}</span></div>'
        for x in r.transcript.turns
    )
    rec = r.record
    cost_line = (
        f"{_usd(r.cost_total_usd)} · {r.tokens_total:,} tok · "
        f"{len(r.cost.llm_calls)} LLM calls"
        f"{' (cached)' if all(u.cached for u in r.cost.llm_calls) else ''}"
    )
    return f"""
<article class="call" id="{e(r.call_id)}">
  <div class="head">
    <div>
      <div class="kicker">{e(r.call_id)}{" · synthetic" if r.synthetic else ""}</div>
      <h3>{e(scen or rec.summary[:80])}</h3>
      <div class="muted" style="font-size:13px">{e(r.policy_number or "no policy")} ·
        intent <code>{e(rec.intent)}</code> · {e(rec.resolution)} · sentiment {e(rec.sentiment)}
        {" · callback needed" if rec.callback_needed else ""}</div>
    </div>
    <div class="meta">
      <span class="score">{r.score_pct:.0f}%</span>
      <span class="badge q-{t.queue}">{e(QUEUE_LABEL[t.queue])}</span>
    </div>
  </div>
  <div class="body">
    <div>
      <div class="label">Summary</div><p style="margin:0">{e(rec.summary)}</p>
      <div class="label">Stages (after critic)</div>
      {"".join(_stage_row(s) for s in r.final_stages)}
      <div class="label">Triage</div>
      <ul class="reasons">{"".join(f"<li>{e(x)}</li>" for x in t.reasons)}</ul>
      <div class="label">Critic · {e(r.critic.verdict.replace("_", " "))}</div>
      <p style="margin:0;font-size:14px">{e(r.critic.comment)}</p>
      {f'<ul class="flags">{corr}</ul>' if corr else ""}
      <div class="label">Cost</div><span class="mono">{e(cost_line)}</span>
      <div style="margin-top:var(--space-2)">{expect}</div>
    </div>
    <div>
      <div class="label">Flags</div><ul class="flags">{flags}</ul>
      <div class="label">Fact check vs CRM</div>{fc}
      <details><summary>Transcript ({len(r.transcript.turns)} turns)</summary>{turns}</details>
    </div>
  </div>
</article>"""


def render_html(
    results: list[CallResult], settings: Settings | None = None, title: str = "Call QA report"
) -> str:
    s = settings or load_settings()
    m = metrics(results)
    ordered = sorted(results, key=lambda r: (QUEUE_ORDER[r.triage.queue], r.score_pct))
    synthetic = any(r.synthetic for r in results)
    fake = any(p.startswith("fake") for p in m["providers"])

    queue_rows = (
        "".join(
            f'<tr><td><span class="badge q-{r.triage.queue}">{e(QUEUE_LABEL[r.triage.queue])}</span></td>'
            f'<td><a href="#{e(r.call_id)}" style="color:var(--content)">{e(r.call_id)}</a><br>'
            f'<span class="faint" style="font-size:12px">{e(r.record.intent)}</span></td>'
            f'<td class="num">{r.score_pct:.0f}%</td>'
            f'<td style="font-size:13px">{e(r.triage.reasons[0] if r.triage.reasons else "")}'
            f"{' <span class=faint>+' + str(len(r.triage.reasons) - 1) + '</span>' if len(r.triage.reasons) > 1 else ''}</td></tr>"
            for r in ordered
            if r.triage.queue != "auto_pass"
        )
        or '<tr><td colspan="4" class="muted">Queue is empty: every call auto-passed.</td></tr>'
    )

    top = m["top_error_codes"]
    peak = max((c for _, c in top), default=1)
    bars = (
        "".join(
            f'<div class="bar"><code>{e(code)}</code><div class="track"><div class="fill" '
            f'style="width:{100 * c / peak:.0f}%"></div></div><span class="mono">{c}</span>'
            f'<span class="t">{e(s.error_title(code))}</span></div>'
            for code, c in top
        )
        or '<p class="muted">No error codes.</p>'
    )

    q = m["queues"]
    stats = "".join(
        [
            _stat(str(m["calls"]), "Calls analyzed", f"{m['llm_calls']} LLM calls"),
            _stat(_pct(m["auto_pass_share"]), "Auto-passed", f"{q['auto_pass']} need no listener"),
            _stat(str(q["human_review"]), "Human review", "normal QA queue"),
            _stat(str(q["urgent"]), "Urgent", "same-day follow-up"),
            _stat(
                _pct(m["hallucination_call_rate"]),
                "Calls w/ hallucination",
                f"{m['claims_mismatched']}/{m['claims_checked']} claims wrong",
            ),
            _stat(
                _usd(m["cost_per_call_usd"]),
                "Cost per call",
                f"total {_usd(m['cost_total_usd'])}, this run {_usd(m['cost_this_run_usd'])}",
            ),
            _stat(
                _pct(m["triage_agreement"]),
                "Triage vs labels",
                f"{m['labeled_calls']} labeled calls",
            ),
        ]
    )
    notices = []
    if synthetic:
        notices.append("All calls, people and policies in this report are synthetic demo data.")
    if fake:
        notices.append(
            "Generated with the offline fake provider (heuristics, no LLM). "
            "Costs are zero by construction."
        )
    notice = "".join(f'<p class="notice">{e(n)}</p>' for n in notices)
    cards = (
        "".join(_call_card(r, s) for r in ordered)
        or '<div class="empty">No calls analyzed yet. POST a transcript to /calls/analyze.</div>'
    )
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<header class="top">
  <div><div class="kicker">Call QA &amp; guardrails · AI voice agent</div><h1>{e(title)}</h1>
  <div class="muted">{now} · provider {e(", ".join(m["providers"]) or "-")} ·
    rubric {e(s.rubric.get("version", ""))} · rules {e(s.rules.get("version", ""))} ·
    triage {e(s.triage.get("version", ""))}</div></div>
  <button class="theme" id="theme" type="button">toggle theme</button>
</header>
{notice}
<div class="stats">{stats}</div>
<div class="grid2">
  <section class="panel"><h2>Review queue</h2>
    <table><tr><th>Queue</th><th>Call</th><th>Score</th><th>Top reason</th></tr>{queue_rows}</table>
  </section>
  <section class="panel"><h2>Top error codes</h2><div class="bars">{bars}</div></section>
</div>
<h2>Calls</h2>
<div class="calls">{cards}</div>
<footer>Compliance rules are a demo list, not legal advice. Triage policy: config/triage.yaml.
Average score {m["avg_score_pct"]:.0f}% · {m["tokens_total"]:,} tokens total.</footer>
</div><script>{JS}</script></body></html>
"""
