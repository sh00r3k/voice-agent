# Decisions and rules

Code comments refer to these ids (`ADR-0002`, `AR-1`, `SR-2`, ...). Each rule names what enforces
it: a rule with no enforcer is a wish.

## Architecture decisions

**ADR-0001. One repo; `callqa/` is the donor.** The project started as a post-call QA and
guardrail module for US-insurance voice agents (`callqa/`). The multi-tenant core grew next to
it, taking the guardrail, fact check, QA and simulator ideas part by part into `core/` and
replacing the EN/ES extractors with Russian ones. `callqa/` is kept as is and is not developed
further.

**ADR-0002. One Postgres for data and the job queue.** Jobs are enqueued in the same transaction
as the data they belong to and claimed with `FOR UPDATE SKIP LOCKED`. A claim is a short
transaction that sets a lease (`locked_until`, `lease_token`); the handler runs outside it and
extends the lease as a heartbeat. Complete and fail accept only a live token, so a worker that
lost its lease cannot overwrite a result. Handlers are idempotent; a `dedupe_key` unique index
stops duplicate enqueues. Tenant isolation is RLS with `SET LOCAL app.tenant_id`. Redis holds
only the per-call turn buffer and the worker registry. *Rejected:* RabbitMQ / BullMQ: another
service and no atomicity with the data at this load. Revisit at thousands of jobs per second.

**ADR-0003. Own call orchestration on Pipecat.** A packaged voice platform does not let you put
your own check between the LLM and TTS. The call is run by our worker on Pipecat (Python, same
language as the guardrail and QA). STT, LLM, TTS and telephony are interfaces with a fallback
each. Providers are chosen by a measured spike: latency on 8 kHz phone audio, WER on numbers
and names, price per minute, two-way media.

**ADR-0004. Personal data stays in-region; production uses an allowlist.** In production the
process refuses to start if a provider URL is not on the allowlist (`core/security/allowlist.py`).
The service is a processor on behalf of the tenant. Viewing recordings and transcripts is a
separate audited action with a reason.

**ADR-0005. Outbound calls are service calls only.** Allowed: booking confirmation, reminder,
order ready, callback strictly on the caller's request with a consent record naming the caller.
Not allowed: advertising, upsell, cold or bought lists. A campaign kind outside the allowed set
cannot be created. Consent is checked right before each dial.

**ADR-0006. One core, vertical packs as data.** The core knows nothing about verticals. A pack is
versioned data (`packs/<id>/pack.yaml`): scenarios, tools, guardrail rules, phrases, recording
and escalation policy, regression scenarios. A tenant can change only the fields the pack marks
as customizable. Activating a pack version requires a green regression. Core work types:
`booking`, `order`, `intake`; a new vertical first tries to fit them.

**ADR-0007. Open models on own GPUs are a candidate.** Open STT / LLM / TTS on rented GPUs are
measured against the hosted candidates with the same metrics. The GPU price is part of the
per-minute cost.

**ADR-0008. Two exits per milestone; a GPU rule.** *Build-exit:* code on fakes and synthetic
data, green regression. *Launch-exit:* a real stand, closed legal gates, a pilot. GPU models are
chosen only if `P = C_gpu / (T - C_rest)` minutes per month fit the expected load, where
`C_gpu` is the monthly GPU cost with a reserve, `T` the target cost per minute and `C_rest` the
rest of the per-minute cost.

**ADR-0009. Local voice stand.** For development there is a stand that runs speech models on a
local GPU (`deploy/model-gpu/`), an OpenAI-compatible LLM endpoint, and a browser phone instead
of telephony (`apps/devphone/`). It runs only with `APP_ENV=development` and synthetic data;
the production allowlist rejects its providers. Some voices on the stand have non-commercial
licenses and never ship.

## Rules

| Id | Rule | Enforced by |
| --- | --- | --- |
| AR-1 | `core/` does not import `packs/`, `apps/` or `callqa/` | `scripts/gauntlet/check_boundaries.py` |
| AR-2 | Code decides on transfer to a person; the model can only suggest | dialog tests, regression |
| AR-3 | Side effects only through the tool gateway | tests, network-import check in `check_boundaries.py` |
| AR-4 | Migrations only go forward | review |
| AR-5 | External writes are idempotent; job delivery is at least once | redelivery tests |
| SR-1 | No personal data in logs: `call_id` and hashes only | logging test |
| SR-2 | Production uses allowlisted providers only | config test, refusal at start |
| SR-3 | Tenant isolation through RLS; no tenant context means zero rows | isolation tests |
| SR-4 | Development uses synthetic data only | process |
| SR-5 | Access to recordings and transcripts is written to `audit_log` | API tests; SSH session audit hook |
| SR-6 | Secrets only through the environment | secret scan on commit |
| VR-1 | Every sentence passes the guardrail before TTS | pipeline tests |
| VR-2 | No figure without a source: price, address, slot come from the tenant's data | guardrail, regression |
| VR-3 | "You're booked" only after a confirmed booking | rule `G-BOOKED` |
| VR-4 | No medical or legal advice | guardrail, regression |
| VR-5 | Outbound only through the consent gate right before the dial | dialer tests |
| WR-3 | A red regression blocks a voice rollout | CI |
| WR-4 | Legal gates close before real calls | `config/legal-gates.yaml`, checked at pack activation |

## Milestones

Code comments mention milestones `M1`…`M12`. They are build steps, all of them done on fakes:

| M | Scope |
| --- | --- |
| M1 | Postgres, RLS, job queue, audit log |
| M2 | voice runtime: a call with transfer to a person, failover, barge-in |
| M3 | conversation engine: simulator, packs, dialog machine, Russian guardrail |
| M4 | booking integrations: adapter interface, caches, races |
| M5 | post-call QA, triage, feedback |
| M6 | operator console, minute metering |
| M7 | operations: compose, monitoring, backups, legal gates in code |
| M8-M12 | vertical packs (clinic, beauty / dental, orders, intake) and service outbound |
