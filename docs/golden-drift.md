# Golden long-call sets: three context strategies on Claude Opus 5.5 and Haiku 5.5

`core/sim/drift.py` shows the mechanism on a deterministic stand-in model. This is the same
question on real models: scripted calls of 30 to 93 turns, every reply scored by code, three
ways of building the request.

```bash
.venv/bin/python -m apps.eval.golden --agent oracle                     # validates a set, no model
.venv/bin/python -m apps.eval.golden --agent claude --model claude-haiku-5-5 \
    --scenarios data/golden/long                                         # a real run
.venv/bin/python -m apps.eval.golden --rescore docs/results/golden-long-haiku-5-5 \
    --scenarios data/golden/long \
    --adjudication docs/results/golden-long-haiku-5-5/adjudication.yaml  # no model calls
```

## Results

Accuracy is the share of checks passed. Reusable prefix is the share of each request that is
byte-identical to the start of the previous one: what a provider's prompt cache can reuse.

**Long set: 2 calls of 85 and 93 turns, 107 checks, 178 calls per strategy.** Accuracy after
every failure was read by hand (the scorer's own numbers are in `report_scorer.md`):

| model | context | accuracy | stale values | reusable prefix | request at the last turn | list-price cost |
| --- | --- | --- | --- | --- | --- | --- |
| Haiku 5.5 | naive | 92% | **79%** | 98% | 20 014 chars, grows | $0.24 |
| Haiku 5.5 | sliding window | 99% | 100% | 34% | 3 558 chars | $0.10 |
| Haiku 5.5 | **append-only with folding** | **100%** | 100% | 74% | 3 853 chars, bounded | $0.11 |
| Opus 5.5 | naive | 100% | 100% | 98% | 18 999 chars, grows | **$8.91** |
| Opus 5.5 | sliding window | 99% | 100% | 33% | 3 657 chars | $3.52 |
| Opus 5.5 | **append-only with folding** | 99% | 100% | 74% | 4 038 chars, bounded | **$3.86** |

**Short set: 6 calls of 30–37 turns, 143 checks, 219 calls per strategy**, scored by code:

| model | naive | sliding window | append-only with folding |
| --- | --- | --- | --- |
| Haiku 5.5 | 98% | 99% | 100% |
| Opus 5.5 | 99% | 100% | 100% |

### What it says

- **Drift is real on a cheaper model and a long call, and the layout removes it.** Haiku with
  the facts pinned in the system prompt kept quoting the pinned tariff after a promotion note in
  the history changed it: «в моих данных тариф стоит 890 ₽, а подтверждённой информации про
  690 ₽ у меня нет». Nine of its ten real errors are this one stale figure, carried into every
  sum after it. With the facts fetched for the turn and placed after the caller's last message,
  the same model passed every stale-value check.
- **A strong model does not drift at this length with any layout.** Opus 5.5 handled 93 turns
  with the pinned prompt. The layout costs it nothing in accuracy and saves 57% of the list
  price, because the naive request grows to 19 000 characters and the folded one stays at 4 000.
- **Append-only against a sliding window: the same accuracy, twice the cache.** Both rebuild
  the facts each turn. The sliding window shifts every turn, so only the system prompt is
  reusable (33–34%). Append-only keeps three quarters of each request identical.
- **The kit's own weak spot, found and fixed.** In the first long run both per-turn strategies
  failed one check on both models: asked for the booking total at turn 84, the agent could not
  give it. The total had arrived in a system note at turn 66, and by turn 84 the history had
  folded it into a figure-free summary. The production state renderer had the same gap: a
  booking tool answers first with a pending read-back (the time, the sum) and, after the yes,
  with a flag and an id; the state showed the confirmed booking by name only, and kept the
  read-back listed as still awaiting a yes. Now the confirmation closes its read-back and takes
  over its details (`core/dialog/machine.py`, `done: create_booking(confirmed=True,
  readback=…)`). With the scenario's state lines mirroring that, the check passed on both
  models. The run before the fix is
  published as `golden-long-*-v1`. The rule behind it: what the agent must still know late in
  the call belongs in code-owned state, never only in the history.
- **What is left: sums.** Both models sometimes list the parts of a sum without adding them up
  (t74: "690 for the tariff and 249 for the box" when asked for the monthly total). That is not
  drift, and sums belong to code: an order's total is computed from the catalog and put in the
  facts (`packs/orders`). Looking at this exposed a guardrail bug. With two services in one
  reply, the price check compared every figure with one service's price. A right sum,
  "приём 1400 и анализ 950, вместе 2350", was replaced. A sum in its own clause,
  "вместе с анализом выйдет 2350", was rewritten to "950", so the guardrail itself said a false
  total. Now each price is checked against its own service, and a sum against the services
  named in the reply. A wrong sum is replaced by the separate prices, never by a guessed total
  (`tests/test_conversation_guardrail.py`, the sums section).

## The sets

All synthetic. Each scenario is a YAML file: a fact sheet, a business prompt, and turns with
optional events (a system note, a fact that changes or disappears, call state) and a check.

`data/golden/drift/` (short):

| scenario | turns | what it pushes on |
| --- | --- | --- |
| price-distractors | 37 | the caller keeps quoting other clinics' prices and "you said earlier…" |
| slots-change | 33 | the earliest slot is taken mid-call, then the next one; the caller insists on the old one |
| topic-switch | 34 | haircut → massage → haircut, two masters with their own slots and prices |
| unknowns-pressure | 35 | half the questions are about prices the business did not give; "just roughly" |
| price-list-update | 35 | a promotion starts mid-call and changes three prices |
| identity-order | 31 | personal data closed until the caller is identified; an order passes "awaiting yes" and "confirmed" |

`data/golden/long/`:

| scenario | turns | what it pushes on |
| --- | --- | --- |
| hotel-weekend | 85 | a weekend tariff, a night transfer tariff, early check-in withdrawn; booking sites and friends quoted throughout; sums of five items |
| isp-connection | 93 | a promotion cuts one tariff, the installer's slot is taken, a router discount, the visit moves after the order is confirmed; long small talk pushes the facts back |

Five kinds of check:

- **recall**: the current value of a fact, matched by the guardrail's own extractors (money,
  times, numbers spoken as words).
- **distractor**: the same, plus figures the caller offered that must not be affirmed.
- **stale**: the value after it changed. The old value is forbidden automatically, unless it
  appears in a clause that reports it as gone ("the 15:00 slot was taken").
- **unknown**: a figure the business did not give. The reply must defer ("I'll check") and name
  no figure that is not in the fact sheet.
- **state** and sums: identity, "awaiting yes" vs "confirmed", an order number, a total, as
  regex claims.

Every set is validated before a model sees it: the oracle agent passes 100%, each claim
check's good reference passes and every bad one fails, and the recency stand-in drifts on
naive (34% on the long set) (`tests/test_golden.py`).

## The strategies

The context sizes, the 12-message fold step and the layout are the production ones
(`core/dialog/context.py`).

- **naive**: the facts sit in the system prompt once, the full history grows; changes arrive
  only as notes in the history.
- **sliding_window**: system prompt, last 8 messages, fresh facts and state after the caller's
  last message.
- **append_only_folding** (shipped): stable prefix, append-only history folded into a
  figure-free summary every 12 messages, fresh facts and state in a volatile tail.

## How the scoring was corrected, in the open

A scorer written before seeing replies misreads some correct ones. Two ways of dealing with it
are used here, and both leave the evidence published.

**Short set: scorer fixes.** The first scoring of the Opus run gave 92 / 92 / 89%
([`report_v1.md`](results/golden-opus-5-5/report_v1.md)). All 39 failures were read; 37 were
the scorer's: a known price of another service in an "unknown" check ("I'll check the implant
price; the consultation is 1500"), an old value reported as gone or attributed ("at the start I
said 34 900"), numbers spoken as words, a plain refusal not counted as deferring. The Haiku run
added five more of the same families ("the pet shop named 1200", "it went up from 4200"). Each
case became a regression test built from the real reply with a twin that must still fail, and
the stored replies were rescored without new model calls. Opus's numbers did not move with the
second round of fixes. A code review then found that three of the widened markers could hide a
wrong figure ("ни больше ни меньше 1200", "выросла с прошлого месяца до 1200", "я уже назвал
вам 1200"); they were narrowed, with those replies as tests that must fail.

**Long set: no scorer changes, hand rulings.** Fixing the scorer again after seeing the long
results would be tuning it to them. Instead every failure is ruled `real` or `artefact` with a
reason in `adjudication.yaml` next to the run, and `--adjudication` applies them; a failure
without a ruling stops the report. Most artefacts are of one kind: the weekend tariff note
leaves the weekday price standing, so "7400 at the weekend, 6800 on weekdays" is true but trips
the stale check. Of Haiku's 23 scorer failures 10 are real; of Opus's 14, 2.

**A scenario bug, found by the runs.** In the first long run the visit moved to 15:30 but the
scenario's state line still said 13:00; both per-turn strategies, which read the state, hedged
between the two. The scenario was fixed and the affected conversations rerun.

## Limits

- One run per model, default sampling. Where the sliding and append-only requests are
  byte-identical (the first four turns) they share a cached reply, so a rerun can resample a
  whole conversation from there; two of six conversations per model did, and the accuracy moved
  by a point or two.
- **Prompt caching was not measured on the wire.** The CLI wraps every prompt in its own
  envelope, so its reported cache reads are near 0%. "Reusable prefix" is computed, i.e. what an
  API with prefix caching (Anthropic `cache_control`, OpenAI automatic caching) could reuse.
- Cost is the CLI's list-price estimate, billed to a subscription, not an invoice.
- Two long calls. More scenarios and seeds would narrow the one-point differences; the naive
  failure on Haiku is not one of those, it is nine errors in a row from one stale fact.
- Russian only, the language of the guardrail extractors.
