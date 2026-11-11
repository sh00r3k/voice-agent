# Long-conversation drift

**Symptom.** An AI phone agent is correct for the first few minutes, then starts quoting a price
the caller mentioned, repeats a slot that was taken five minutes ago, or forgets that the
caller was already verified. The longer the call, the worse it gets.

**Why it happens.** The usual pipeline appends every turn to one growing chat history and sends
all of it to the model. Three things then go wrong at once:

1. The facts live in the system prompt at the top. After 30 turns they are thousands of tokens
   away from the question, while the caller's own figures ("my neighbour paid $300") sit right
   next to it. Models weight what is close (recency bias, "lost in the middle").
2. The facts were fetched at call start. A slot taken or a balance posted mid-call is still the
   old value in the prompt.
3. The model's own earlier answers are in the history. One wrong figure becomes the "most
   recent" figure and gets repeated: the error compounds.

A bigger context window does not fix any of these. It makes the distance larger.

**The constraint.** The obvious fix, rebuilding a short context every turn, destroys prompt
caching. On a long call the cached prefix is most of the time to first token and most of the
input cost, so the fix has to keep the prefix stable.

## The kit

| # | Measure | Where | Status |
| --- | --- | --- | --- |
| 1 | Dialog state lives in code, not in the model's memory | `core/dialog/state.py`, `core/dialog/machine.py` | implemented |
| 2 | Three-zone context: stable prefix, append-only history, volatile tail | `core/dialog/context.py` | implemented |
| 3 | Facts fetched for every turn, placed last | `apps/voice/dialog.py` (`CallDialog.context`) | implemented |
| 4 | Older turns fold into a figure-free summary, in steps | `WindowPolicy`, `mask_figures` | implemented, extractive summary |
| 5 | Prompt-cache breakpoints at the end of each reusable zone | `ChatMessage.cache`, `core/providers/openai_llm.py` | implemented, `LLM_CACHE_CONTROL=on` |
| 6 | Current stage of the scenario in the state block | `DialogMachine.stage` | implemented, derived from state |
| 7 | Pending operations read back until an explicit yes; confirmed ones keep their details | `context_lines`: `awaiting the caller's yes`, `done:` | implemented |
| 8 | Guardrail corrections fed back to the model | `DialogState.last_corrections` | implemented |
| 9 | Deterministic number check before TTS | `core/guardrail/engine.py` (G-FACT and friends) | implemented |
| 10 | History holds only what the caller actually heard | `apps/voice/dialog.py` (`played` / `finish`) | implemented |
| 11 | Simulator with accuracy by turn number and cache reuse | `core/sim/drift.py`, `tests/test_dialog_context.py` | implemented, stand-in model |
| 11a | Golden sets on real models, 30–93 turns | `core/sim/golden/`, `data/golden/`, [`golden-drift.md`](golden-drift.md) | Opus 5.5 and Haiku 5.5 |
| 12 | LLM summary of folded turns, off the hot path | `Summarizer` seam | not built |
| 13 | Explicit per-scenario step machine | — | not built; #6 derives the stage from state |

### 1. State in code

Identification, confirmed bookings, pending read-backs, disclosures still owed, failed tools,
the last guardrail corrections and the decision to transfer are fields of `DialogState`,
written only by code. The model reads them every turn as a rendered block
(`DialogMachine.context_lines`). It cannot "forget" that the caller was verified, and it cannot
claim a booking the booking system did not confirm: the guardrail reads the same state (`VR-3`).
A confirmed operation closes its read-back and keeps its details in that block
(`done: create_booking(confirmed=True, readback=…)`): once the history folds, the read-back is
nowhere else the model can see. The golden runs found
this gap; see [`golden-drift.md`](golden-drift.md).

### 2. Three zones, laid out for prompt caching

```text
stable    [system] base prompt + pack prompt + tools    identical for every call of a pack   cached ◆
          [system] context protocol (constant)          how to read the zones below         cached ◆
append    [system] summary of folded turns              changes only at a fold               cached ◆
          [...]    verbatim turns, append-only          grows by one turn per turn           cached ◆ (last)
volatile  [system] call state + facts for this turn     rebuilt every turn, never stored     not cached
```

◆ = cache breakpoint (`ChatMessage.cache=True`). At most three per request: the protocol, the
summary once there is one, and the last verbatim message. That fits the four explicit
breakpoints Anthropic-style caching allows.

- **The stable zone is byte-identical across calls.** No call id, time or caller data goes into
  the system prompt; it depends only on the pack and its tools, so every call of a pack reuses
  it. The constant instructions about how to use the facts sit here too, so they are cached;
  the tail carries only data and a one-line reminder.
- **History is append-only between folds.** The verbatim part grows from `min_recent` (8) to
  `max_recent` (20) messages. Then the oldest 12 fold into the summary in one step and the
  prefix is rewritten once. The fold point depends only on the message count
  (`WindowPolicy.folded`), so it is deterministic and the same bytes come back every turn in
  between. A fold every 6 turns costs one cache write; a window sliding every turn would cost
  one every turn.
- **The tail is last and ephemeral.** State and facts go after the caller's latest message, the
  closest position to the answer. They are rebuilt from code every turn and never written to
  history, so they never invalidate the prefix and never pile up stale copies.
- **Facts are fetched for this turn** through the guardrail's own fact source (cache tables with
  a max age per kind; stale data is left out, not shown). If the database is down, the snapshot
  pinned at call start is used and the guardrail still checks against it.
- **The summary has no figures.** Older figures may be stale or may be the caller's own, so
  `mask_figures` replaces every number with `#`. Topics survive; numbers come only from the
  tail. The summary must be deterministic for the same folded turns, or the cache breaks.

Wire format: by default messages go out as plain strings, so providers with automatic prefix
caching (OpenAI-style, prefixes of 1024+ tokens) see identical bytes. With
`LLM_CACHE_CONTROL=on` a breakpoint message is sent as a text part with
`cache_control: {"type": "ephemeral"}` for gateways and models that need explicit markers.
Moving the last breakpoint forward each turn is the normal multi-turn pattern: the provider
finds the previous turn's prefix as a cache hit and writes the new one.

Caveats:

- Some OpenAI-compatible gateways hoist every `system` message to the top. With such a gateway
  the tail has to travel as a tagged block inside the last user turn. Not built.
- Cache entries live minutes, not hours. A caller on hold longer than the TTL costs one full
  write on return.
- The local Claude Code adapter keeps a live session and sends only new messages, so it does not
  take the rebuilt context (`keeps_session`); it is a dev-stand provider only.
- The `cache_control` wire shape follows the common gateway convention; check it against the
  chosen provider's current docs before relying on it.

### 3–8. What the tail tells the model

```text
Call state (set by code):
- stage: book is waiting for the caller's explicit yes: read the details back, nothing is done until they confirm
- caller identified: yes
- awaiting the caller's yes: book(slot=16:30)
- your previous reply was corrected by code (G-FACT): do not repeat what was corrected, use the facts block

Facts fetched for this turn (the only figures you may name):
- price · Чистка: 4500 ₽
- slot: 16:30

Reminder: figures only from these facts; done only if confirmed above.
```

- **Stage** is derived from state (transferring / awaiting a yes / done / not identified /
  collecting), so a long detour does not reset the flow. The order of the remaining steps is
  still in the pack prompt; an explicit per-scenario step machine is the next step.
- **Pending read-back** keeps "I booked you" from being said before the caller's yes, however
  many turns the confirmation takes.
- **Correction feedback** closes the compounding loop: when the guardrail rewrote a figure, the
  model is told next turn instead of seeing its corrected sentence and guessing why.
  Housekeeping rewrites (disclosure prefix, style) are not reported.

### 9. Deterministic number check before TTS

The context lowers how often the model is wrong; it does not make it right. Every sentence still
passes the guardrail before TTS: prices, times, addresses and phone numbers are extracted with
code and compared with the facts. A mismatch is rewritten to the fact or the sentence is
replaced; a figure with no fact behind it is not spoken.

### 10. Barge-in: history holds what was said

A reply is committed to history only when the transport reports it played
(`CallDialog.played`); on barge-in only the released part is kept and marked interrupted
(`CallDialog.finish`). An interrupted disclosure stays owed. Otherwise the model "remembers"
telling the caller something they never heard.

## Measuring it: `core/sim/drift.py`

```bash
.venv/bin/python -m core.sim.drift --turns 40 --out out/drift.json
```

The script is a 40-turn call to a service business. Every third turn the caller asks for the
price of a cleaning or the earliest free slot; the turns in between carry distractor figures
("my neighbour paid 3000", "I'd prefer 18:00"). At turn 14 the 15:00 slot is taken, so the
right answer changes to 16:30. Every turn builds a request, as a live call would, and the
harness counts how much of it is a prefix identical to the previous request (a cache read).

The model is a **deterministic stand-in**, not a real LLM. It follows a facts block while that
block is within its effective attention (2,500 characters), and otherwise answers with the
most recent matching figure it can see. That models the failure modes above, so the harness
runs in CI in milliseconds. Any callable with the same `Model` signature can replace it.

| context | turns 1-10 | 11-20 | 21-30 | 31-40 | first wrong | prefix reused | uncached chars / turn | prompt at turn 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive: facts pinned in the system prompt, full history | 100% | 67% | 0% | 0% | 15 | 95% | 112 | 4552, grows without bound |
| sliding window: fresh facts last, last 8 messages | 100% | 100% | 100% | 100% | none | 29% | 1673 | 2546 |
| **append-only with stepwise folding** (shipped) | 100% | 100% | 100% | 100% | none | 79% | 536 | 3212, bounded |

Reading it:

- **Naive** caches best and is wrong: turn 15 quotes the taken slot while the facts are still in
  view; turn 21 repeats its own wrong answer; from turn 24 it quotes the caller's 3900 / 3000
  and 11:30. Its prompt doubles from 40 to 80 turns.
- **Sliding window** is right and pays for it: the prefix breaks every turn after the system
  prompt.
- **Append-only with folding** is right and keeps most of the prefix: the uncached part per turn
  is the tail plus the new turn, and once per fold the summary. With a real system prompt
  (pack prompt and tools are thousands of tokens, not the toy 130 characters here) the reused
  share is higher still.

**What this proves and what it does not.** It proves the mechanism: with this layout the right
figure is always the closest one, fresh and unambiguous, at any call length, and the prefix stays
cacheable. It does not give a number for a real model. That is
[`golden-drift.md`](golden-drift.md): on calls of 85–93 turns Haiku 5.5 drifts with the facts
pinned at the start (79% on values that changed mid-call) and passes every such check with this
layout; Opus 5.5 does not drift at that length with any layout, and the folded request costs it
57% less.
