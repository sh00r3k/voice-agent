# Architecture

Target state. Decisions and rules are in [`decisions.md`](decisions.md). Everything below runs
on fakes and synthetic data; see the root README for what is and is not real.

## System

```text
caller -> telephony / SIP provider -> api (webhook, call control)
                  | media WebSocket
                  v
            voice-worker: VAD / end of turn -> STT -> input guard -> LLM (sentence stream)
                  |                               -> guardrail -> TTS -> caller
                  |-- tool gateway -> schedule / catalog cache, writes to the tenant's system
                  |-- dialog state machine -> transfer to a person
                  v
            Postgres (tenants, calls, jobs, consents, audit)   Redis (turn buffer, call cache)
                  ^                                            object storage (recordings, if allowed)
            jobs-worker: QA, notes, SMS, sync, dialer
            console -> api
```

## Processes

| Process | Does | State | Scale |
| --- | --- | --- | --- |
| `api` | telephony webhooks, console REST | none | by requests, 2+ |
| `voice-worker` | runs live calls | call in memory | 6 calls per process on fakes with Silero VAD: event-loop lag p95 18 ms; at 12 calls p95 49 ms, out of budget. 24 per 4 vCPU is an estimate to confirm on a stand |
| `jobs-worker` | QA, integrations, notifications, dialer | none | by queue age |
| `console` | operator console | static | — |
| `model-gpu` | open STT / LLM / TTS, only if chosen by ADR-0008 | model in memory | by measured parallel streams, with reserve |

## Code layout

```text
core/
  db/             migrations, tenant transactions (RLS), audit
  jobs/           Postgres queue: claim, lease, extend, complete, reap
  dialog/         state machine, tool gateway, per-turn LLM context, input guard
  guardrail/      engine, Russian extractors and normalizer, rules
  providers/      STT, LLM, TTS, telephony: interfaces, fakes, adapters
  integrations/   booking interface, caches, adapters
  packs/          pack schema, loader, activation, extension interface
  qa/             post-call QA and regression
  sim/            pack regression runner, long-call drift harness
  outbound/       consent gate, campaigns, dialer
  ops/            legal gates, partitions, monitoring helpers
packs/<id>/       pack.yaml, prompts, rules, regression scenarios, narrow hooks
apps/             api, voice, worker, console, admin, devphone
callqa/           the original US-insurance QA + guardrail module (see callqa/README.md)
deploy/           compose, Containerfile, systemd, monitoring, runbook
```

The core does not import packs (AR-1). A pack is data plus narrow hooks behind a declared
interface (`core/packs/extension.py`); only `apps/voice/extensions.py` names packs.

## One turn

1. VAD and the end-of-turn detector decide the caller finished.
2. Streaming STT gives the final text; the normalizer turns numbers and dates into canonical form.
3. The input guard flags injections and emergencies. Caller text is data, not instructions.
4. The dialog machine decides first: transfer, canned reply (medical / legal), or model.
5. The LLM context is rebuilt for this turn (see [long-conversation drift](long-conversation-drift.md)).
6. The LLM streams; tools go only through the tool gateway.
7. The guardrail checks every sentence before TTS.
8. Only what the caller actually heard is written to history.

| Link | Budget, ms |
| --- | --- |
| End of turn | 150–300 |
| STT final | 50–150 |
| LLM to the end of the first checkable fragment (≤ 10 tokens) | 400–730 |
| Guardrail | 2–5 |
| TTS to first audio | 75–150 |
| Network and telephony | 100–200 |
| **Target p95** | **≤ 1500** |

The guardrail waits for the end of a fragment, so the LLM is counted to that point, not to the
first token. The first fragment ends at a clause boundary or at 10 tokens. The LLM figures are an
assumption (first token 200–400 ms, 30–50 tokens/s). The sum of upper bounds, 1535 ms, is above
the target: this is a budget, not a p95 forecast. It has to be confirmed by measurement on a
real stand, with tool turns measured separately. If short, end-of-turn wait is cut first.

## Failures

| What happened | Behaviour |
| --- | --- |
| STT drops | reconnect, resend the buffer, then transfer |
| LLM silent for 700 ms | filler phrase, fallback model starts in parallel |
| LLM silent for 1.5 s | fallback model's answer, then transfer |
| LLM or TTS fails mid-reply | the unreleased fragment is dropped, the fallback continues, then transfer |
| TTS unavailable | fallback voice, then canned audio and transfer |
| Redis unavailable | the call continues in memory, the lost buffer is flagged |
| Postgres unavailable | the call continues without writes and booking tools, then transfer |
| Transfer fails | callback request if Postgres is up; otherwise a message to the caller and an alert |
| All worker slots busy | forward to `transfer_target`, alert |
| Booking system unavailable | a request for staff; the bot never says "you're booked" |
| Worker crash | telephony falls back to `transfer_target`; the reaper closes the call |
| Guardrail fails | facts are closed with a stub, cosmetic rules are skipped |

## Data

One Postgres, tenants isolated by RLS (`FORCE ROW LEVEL SECURITY`, policy on
`current_setting('app.tenant_id')`, set with `SET LOCAL` per transaction). Each app role owns no
tables. The `jobs` queue sits in the same database:

```text
enqueue   INSERT in the same transaction as the data   dedupe_key unique while ready/running
claim     claim_jobs(worker, batch, lease, tenant_limit)  short tx, FOR UPDATE SKIP LOCKED,
          per-tenant fairness limit, sets locked_until + lease_token
run       outside any open transaction; extend_lease() is the heartbeat
finish    complete_job / fail_job accept only a live token: a lost lease cannot write
reap      reap_expired() returns expired leases to ready, or to dead after max_attempts
```

Monitoring watches queue age and `xmin` age: a long transaction is what kills a Postgres queue,
so none is held across a handler.

## Deploy and drain

One image, a different command per process, compose on a VM. Voice rollout is blue/green:
`voice-blue` and `voice-green` with a one-hour `stop_grace_period`. On `SIGTERM` a voice worker
stops taking new calls (the registry heartbeat reports `draining`, `/healthz` says so), lets
active calls finish up to the drain limit, then exits. The new colour receives calls through the
worker registry. A smoke test runs after each deploy.
