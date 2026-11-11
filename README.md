# voice-agent

A multi-tenant core for AI phone agents that answer for a business: book a slot, take an order,
qualify a request, make a service callback, hand the caller to a person. The focus is not the
voice, it is **correctness**: every sentence the model produces is checked against the tenant's
own data before it is spoken, and every call is checked again afterwards.

> **Status: prototype.** Everything runs on fake providers and synthetic data. There is no
> production traffic, no signed telephony contract and no real tenant. Latency and capacity
> figures below are from fakes and a local stand, and are labelled as such. Conversations and
> packs are Russian-language; `callqa/`, the module the project grew from, is English/Spanish
> for US insurance.

## The problem

An LLM phone agent fails in ways that cost more than a bad tone:

- it names a price, a slot or a deductible that is not in the system of record;
- it says "you're booked" when the booking call failed;
- it promises what only a person may promise, or gives medical / legal advice;
- it keeps talking when the caller asks for a person;
- on long calls it **drifts**: the facts it was given at the start lose to the caller's own
  numbers and to its own earlier mistakes.

Prompting reduces these. It does not bound them. This repo puts code between the model and the
speaker, and keeps the facts, the state and the decisions that matter in code.

## Architecture

```text
caller -> telephony -> api (webhook) --media ws--> voice-worker (Pipecat)
                                                    |
     VAD / end of turn -> STT -> input guard -> dialog machine --+--> transfer to a person
                                                                 |
                       per-turn context -> LLM (streamed) -> guardrail -> TTS -> caller
                                              |                  ^
                                         tool gateway       facts (tenant's CRM / booking
                                              |              system, cached with max age)
                                              v
                         Postgres: tenants (RLS), calls, jobs queue, consents, audit
                                              ^
                         jobs-worker: post-call QA + fact check, sync, notifications, dialer
```

Full description: [`docs/architecture.md`](docs/architecture.md). Decisions and the rules they
enforce: [`docs/decisions.md`](docs/decisions.md).

### Guardrail before TTS (`core/guardrail/`)

The LLM streams; the guardrail checks each fragment at a clause boundary (≤ 10 tokens) before
it reaches TTS. Prices, times, addresses and phone numbers are extracted by code (Russian
numerals in digits and words, normalised) and compared with the facts snapshot. A wrong figure
is rewritten to the fact, an unsupported one is replaced, a forbidden promise ends the reply,
and a reply nobody has heard yet can be regenerated once with the rule named. Sums are code's
too: an order's total is computed from the catalog and added to the facts, and a sum the model
says ("1400 and 950, together 2350") must equal the prices of the services named in that reply.
A wrong sum is never corrected to a guessed one; the reply then names each price. Rules are pack
data (`packs/<id>/pack.yaml`), and a pack version cannot be activated without a green
regression. Budget: 2–5 ms per fragment (the `callqa` version measured p95 2.3 ms on a real run).

### Fact check against the system of record (`core/qa/`, `callqa/factcheck.py`)

After the call, claims are extracted from the transcript and compared by code with the facts
the guardrail held: "agent said 3000, catalog has 4500" is a reproducible, explainable flag,
not a model opinion. A critic model may escalate a finding, never silently drop a
deterministic one. Triage sends the call to auto-pass, review or urgent.

### Long-conversation drift, without losing the prompt cache (`core/dialog/context.py`)

The request has three zones. A **stable prefix** (system prompt, pack prompt, tools, a constant
context protocol) is byte-identical for every call of a pack. An **append-only history** grows
turn by turn, and every 6 turns its oldest part folds into a figure-free summary in one step, so
the prefix changes once per fold instead of every turn. A **volatile tail** after the caller's
last message carries the code-owned call state and the facts **fetched for this turn**. It
includes the scenario stage, operations awaiting a yes, and last turn's guardrail corrections.
It is rebuilt every turn and never stored. Cache breakpoints mark the end of each reusable zone.
Barge-in commits only what the caller actually heard.

A 40-turn simulator measures accuracy by turn number and how much of each request is a prefix
reused from the previous one:

| context | turns 1-10 | 11-20 | 21-30 | 31-40 | prefix reused |
| --- | --- | --- | --- | --- | --- |
| naive: facts in the system prompt, full history | 100% | 67% | 0% | 0% | 95% |
| sliding window of fresh context | 100% | 100% | 100% | 100% | 29% |
| append-only with stepwise folding (shipped) | 100% | 100% | 100% | 100% | 79% |

The model in that harness is a deterministic stand-in for recency bias, not a real LLM; the full
kit, the caching layout and what the numbers do and do not prove are in
[`docs/long-conversation-drift.md`](docs/long-conversation-drift.md).

The same three strategies on real models, over golden sets of synthetic calls with
code-scored checks (recall, the caller's distractor figures, values that change mid-call,
prices the business never gave, identity and order state). Two calls of 85 and 93 turns,
107 checks, every failure read by hand:

| model | context | accuracy | stale values | reusable prefix | request at the last turn | list-price cost |
| --- | --- | --- | --- | --- | --- | --- |
| Haiku 5.5 | naive | 92% | 79% | 98% | 20 014 chars, grows | $0.24 |
| Haiku 5.5 | sliding window | 99% | 100% | 34% | 3 558 chars | $0.10 |
| Haiku 5.5 | append-only with folding | **100%** | 100% | 74% | 3 853 chars | $0.11 |
| Opus 5.5 | naive | 100% | 100% | 98% | 18 999 chars, grows | $8.91 |
| Opus 5.5 | append-only with folding | 99% | 100% | 74% | 4 038 chars | $3.86 |

The cheaper model drifts on a long call: with the facts pinned at the start, it kept quoting a
tariff that a mid-call note had changed, and carried it into every sum after. Facts fetched per
turn fix that. The strong model does not drift at this length with any layout, and the folded
request costs it 57% less. The runs also found a gap in the kit: a confirmed operation's details
lived only in the history and were lost when it folded. Code-owned state now keeps them. Sets,
hand rulings, scorer corrections and caveats:
[`docs/golden-drift.md`](docs/golden-drift.md).

### Multi-tenancy (`core/db/`)

One Postgres, row-level security on every tenant table (`FORCE ROW LEVEL SECURITY`, policy on
`app.tenant_id` set with `SET LOCAL` per transaction). App roles own no tables; no tenant
context means zero rows. Isolation is covered by integration tests against a real Postgres.

### Job queue on Postgres (`core/jobs/`, `core/db/migrations/0002_jobs.sql`)

Jobs are enqueued in the same transaction as the data. `claim_jobs` is a short transaction with
`FOR UPDATE SKIP LOCKED` and a per-tenant fairness limit; it sets a lease (`locked_until`,
`lease_token`). The handler runs outside any open transaction and extends the lease as a
heartbeat. `complete` / `fail` accept only a live token, so a worker that lost its lease cannot
write. A `dedupe_key` index blocks duplicate enqueues; handlers are idempotent; expired leases
are reaped back to ready or to dead. Monitoring watches the oldest ready job and `xmin` age.

### Graceful shutdown and drain (`apps/voice/app.py`)

On `SIGTERM` a voice worker stops taking calls (its registry heartbeat and `/healthz` report
`draining`), lets active calls finish up to the drain limit, then exits. Rollout is blue/green
with a one-hour grace period, so a deploy does not drop a live call. If a worker dies, telephony
falls back to the tenant's transfer number and a reaper closes the call record.

### Failover in the call (`apps/voice/resilient.py`)

Filler phrase at 700 ms of LLM silence with a fallback model started in parallel; fallback
answer at 1.5 s; mid-reply failure drops the unreleased fragment and continues on the fallback;
then a person. STT and TTS have the same ladder. The transfer decision is made by code, never
by the model.

## Run it on fakes

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), and podman or docker for the integration
tests.

```bash
uv venv -p 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'

# unit tests, no database, ~1 min
.venv/bin/python -m pytest -q -m 'not integration and not slow'

# full suite against a throwaway local Postgres (RLS, queue races, outbound flow)
scripts/dev/test-db.sh && .venv/bin/python -m pytest -q

# long-call drift: accuracy by turn number, naive vs per-turn context
.venv/bin/python -m core.sim.drift --turns 40

# golden long-call sets: validate offline, or run on Claude via the local Claude Code CLI
.venv/bin/python -m apps.eval.golden --agent oracle
.venv/bin/python -m apps.eval.golden --agent claude --model claude-haiku-5-5 --scenarios data/golden/long

# a pack's regression through the real dialog machine and guardrail
.venv/bin/python -m core.sim packs/reference

# concurrent calls through the real Pipecat pipeline on fake providers
.venv/bin/python -m apps.voice.loadtest --calls 6 --seconds 30 --vad

# operator console with in-memory data (needs the test Postgres)
.venv/bin/python -m apps.console.demo

# the original US-insurance QA + guardrail module, offline
.venv/bin/python -m callqa simulate data/scenarios/*.yaml --out out-fake --provider fake
```

CI runs ruff, the core/pack boundary check, mypy (strict on `core` and `apps`), the full test
suite against Postgres 16, and the pack regressions.

## Decisions and trade-offs

| Decision | Instead of | Why | Cost |
| --- | --- | --- | --- |
| Own orchestration on Pipecat | a hosted voice platform | the check between LLM and TTS is the product; platforms don't expose that seam | we own barge-in, failover, drain |
| Fragment-level guardrail before TTS | post-hoc checks only | a wrong figure must not be heard | waits for a clause boundary: ~one fragment of latency |
| Facts and state in code; append-only history with stepwise folding, volatile tail | one growing history, or a window rebuilt every turn | fresh, unambiguous facts at any call length and a prefix that stays cached | a fact-source read per turn; one cache write per fold; incompatible with session-keeping LLM APIs |
| Deterministic extractors and rules | an LLM judge in the hot path | 2–5 ms, reproducible, explainable | per-language extractors to maintain; paraphrases can slip past |
| Postgres queue with leases | RabbitMQ / Redis queues | atomic with the data, one service less | revisit at thousands of jobs/s; long transactions forbidden |
| RLS for tenancy | schema or database per tenant | one migration path, isolation enforced by the database | every query runs inside a tenant transaction |
| Vertical packs as versioned data | a product or a prompt per vertical | rules and regressions are testable data | a new vertical must fit `booking` / `order` / `intake` |
| Service outbound only, consent checked at dial time | general outbound | legal exposure of automated advertising calls | fewer use cases |

## Limits

- **No real providers in the loop.** STT, TTS, telephony and the LLM run as fakes in tests; the
  local stand (`apps/devphone`, `deploy/model-gpu`) is development-only. Real latency, WER on
  phone audio and per-minute cost are not measured.
- **Drift on real models is one run per model.** Two long calls and six short ones; repeated
  seeds, more scenarios and calls past 100 turns are not measured.
- **Extractors are rule-based.** They cover the phrasings in the tests and regressions;
  paraphrases outside them can slip past. Over-blocking is the opposite risk.
- **The summary of older turns is extractive.** An LLM summary off the hot path is not built.
- **Cache reuse is computed, not read from a provider.** The golden runs go through the Claude
  Code CLI, which wraps prompts and reports no prefix reuse; provider-reported cached tokens
  through the API (`LLM_CACHE_CONTROL=on`) are not measured.
- **Regression sets are small and partly tuned on.** A held-out set is needed before any claim
  about a production rate.
- **Legal gates are placeholders.** `config/legal-gates.yaml` encodes which actions stay blocked
  until a lawyer closes a question; the questions are an illustrative set, not legal advice.
- **Capacity is from fakes.** 6 calls per voice process kept event-loop lag p95 at 18 ms; 12
  calls went to 49 ms. Per-host numbers need a real stand.

## Layout

```text
core/       tenancy, queue, dialog, guardrail, providers, integrations, packs, QA, sim, outbound, ops
apps/       api, voice worker, jobs worker, console, admin tool, devphone (dev stand)
packs/      reference, clinic, dental, beauty, orders, intake
callqa/     the original post-call QA + guardrail module for US insurance (own README)
deploy/     compose, Containerfile, systemd, monitoring, runbook
docs/       architecture, decisions, long-conversation drift, golden results
data/       synthetic calls, CRM records, caller scenarios, golden long-call set
```

## Background

The post-call QA design (Scorer → Critic → deterministic triage) comes from a QA pipeline the
author built for a call center with human operators: telephony export, Whisper, a two-step LLM
review and a triage rule "score ≥ 60% and the AI agrees with the operator's comment, then nobody
re-listens". There one QA specialist went from covering 36 operators to 146 without hiring, and
the AI closed about 88% of the reviews. This repo applies the same loop to AI agents and adds
what a regulated domain needs: a fact check against the system of record and rules a model
cannot talk its way around.

All data in this repository is synthetic.
