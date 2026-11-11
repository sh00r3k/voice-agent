"""Per-turn LLM context, prompt-cache layout and the long-call drift harness. Synthetic data."""

from __future__ import annotations

from pathlib import Path

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test
from test_voice_runtime import FAST, ScriptedLLM, no_op

from apps.voice.resilient import ResilientLLMService
from core.dialog.context import (
    CONTEXT_PROTOCOL,
    FACTS_HEADER,
    SLIDING,
    SUMMARY_HEADER,
    TurnContext,
    WindowPolicy,
    build_context,
    mask_figures,
)
from core.dialog.machine import DialogMachine
from core.dialog.state import EscalationCause, ToolRecord
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import FactSnapshot, StaticFacts
from core.guardrail.models import Action, Hit, ReplyState
from core.packs.loader import guardrail_config, load_pack
from core.providers.base import ChatMessage
from core.providers.openai_llm import wire_messages
from core.qa.schemas import Fact
from core.sim import drift

FACTS = (Fact(field="price", subject="Чистка", value="4500 ₽"), Fact(field="slot", value="16:30"))
TURN = TurnContext(("caller identified: no",), FACTS)


def call(pairs: int) -> list[ChatMessage]:
    messages = [ChatMessage("system", "base prompt")]
    for i in range(pairs):
        messages.append(ChatMessage("user", f"вопрос {i}: у соседа было 3000 ₽"))
        messages.append(ChatMessage("assistant", f"ответ {i}: в 15:00"))
    return messages


def plain(messages: list[ChatMessage]) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in messages]


# --- layout ----------------------------------------------------------------------------------


def test_short_call_keeps_everything_and_puts_facts_last() -> None:
    window = build_context(call(2), TURN)
    assert plain(window[:2]) == [("system", "base prompt"), ("system", CONTEXT_PROTOCOL)]
    assert plain(window[2:6]) == plain(call(2)[1:])
    last = window[-1]
    assert last.role == "system" and FACTS_HEADER in last.content and not last.cache
    assert "price · Чистка: 4500 ₽" in last.content and "- slot: 16:30" in last.content
    assert "caller identified: no" in last.content
    assert not any(SUMMARY_HEADER in m.content for m in window)


def test_cache_breakpoints_end_each_reusable_zone() -> None:
    window = build_context(call(15), TURN)  # 30 messages: one fold
    marked = [i for i, m in enumerate(window) if m.cache]
    assert len(marked) == 3  # protocol, summary, last verbatim message; within the API limit
    assert window[marked[0]].content == CONTEXT_PROTOCOL
    assert SUMMARY_HEADER in window[marked[1]].content
    assert marked[2] == len(window) - 2  # right before the volatile tail


def test_long_call_folds_older_turns_into_a_summary_without_figures() -> None:
    window = build_context(call(20), TURN, policy=WindowPolicy(min_recent=6, max_recent=12))
    summary = [m for m in window if SUMMARY_HEADER in m.content]
    assert len(summary) == 1
    body = summary[0].content.removeprefix(SUMMARY_HEADER)
    assert "3000" not in body and "15:00" not in body and "#" in body
    verbatim = [m for m in window if m.role != "system"]
    assert 6 <= len(verbatim) <= 12
    assert plain(verbatim) == plain(call(20)[-len(verbatim) :])


def test_prefix_is_byte_identical_between_folds() -> None:
    """The point of folding in steps: consecutive turns reuse everything but the tail."""
    policy = WindowPolicy(min_recent=8, max_recent=20)
    for pairs in range(1, 30):
        before = build_context(call(pairs), TURN, policy=policy)[:-1]
        after = build_context(call(pairs + 1), TURN, policy=policy)[:-1]
        if policy.folded(2 * pairs) == policy.folded(2 * pairs + 2):
            assert plain(after[: len(before)]) == plain(before), pairs


def test_sliding_window_breaks_the_prefix_every_turn() -> None:
    before = build_context(call(12), TURN, policy=SLIDING)[:-1]
    after = build_context(call(13), TURN, policy=SLIDING)[:-1]
    assert plain(after[: len(before)]) != plain(before)


def test_fold_point_moves_in_whole_steps() -> None:
    policy = WindowPolicy(min_recent=8, max_recent=20)
    assert [policy.folded(n) for n in (20, 21, 32, 33, 44, 45)] == [0, 12, 24, 24, 36, 36]
    for n in range(policy.min_recent, 200):
        assert policy.min_recent <= n - policy.folded(n) <= policy.max_recent


def test_the_tail_is_rebuilt_not_stored() -> None:
    again = build_context([*call(3), ChatMessage("user", "ещё")], TURN)
    assert sum(FACTS_HEADER in m.content for m in again) == 1


def test_no_facts_says_so_instead_of_leaving_the_model_to_guess() -> None:
    assert "(none available)" in build_context(call(1), TurnContext())[-1].content


def test_policy_rejects_an_empty_window() -> None:
    with pytest.raises(ValueError):
        WindowPolicy(min_recent=0)
    with pytest.raises(ValueError):
        WindowPolicy(min_recent=8, max_recent=4)


def test_mask_figures_covers_prices_times_and_phones() -> None:
    assert mask_figures("4 500 ₽ в 15:00, тел. +7 999 123-45-67") == "# ₽ в #, тел. +#-#-#"


# --- wire format ------------------------------------------------------------------------------


def test_wire_sends_plain_strings_unless_cache_control_is_on() -> None:
    window = build_context(call(15), TURN)
    assert all(isinstance(m["content"], str) for m in wire_messages(window))
    wired = wire_messages(window, cache_control=True)
    marked = [m for m in wired if isinstance(m["content"], list)]
    assert len(marked) == 3
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert marked[0]["content"][0]["text"] == CONTEXT_PROTOCOL


async def test_the_llm_service_sends_the_rebuilt_window() -> None:
    llm = ScriptedLLM(replies=[("Ок.",)])
    service = ResilientLLMService(
        llm,
        None,
        no_op,
        policy=FAST,
        context=lambda messages: build_context(messages, TurnContext(facts=FACTS)),
    )
    frame = LLMContextFrame(
        LLMContext(messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])
    )
    await run_test(service, frames_to_send=[frame, SleepFrame(sleep=0.1)])
    sent = llm.seen[0]
    assert plain(sent[:3]) == [("system", "s"), ("system", CONTEXT_PROTOCOL), ("user", "q")]
    assert FACTS_HEADER in sent[-1].content


# --- state the model reads ----------------------------------------------------------------------


def machine() -> DialogMachine:
    manifest = load_pack(Path(__file__).parent.parent / "packs" / "dental")
    engine = GuardrailEngine(guardrail_config(manifest), StaticFacts(FactSnapshot()))
    return DialogMachine(manifest, "call", engine)


def test_machine_renders_the_state_the_model_reads() -> None:
    m = machine()
    assert m.context_lines()[:2] == [f"stage: {m.stage()}", "caller identified: no"]
    m.state.confirmed_operations["booking"] = "op-1"
    m.state.tool_records.append(ToolRecord(name="book", ok=False, error="timeout"))
    m.state.escalation = EscalationCause.CALLER_REQUEST
    lines = "\n".join(m.context_lines())
    assert "confirmed in the client's system: booking" in lines
    assert "recent tool failures, do not claim success: book" in lines
    assert "transfer to a person decided: caller_request" in lines
    assert "stage: transferring to a person" in lines


def test_a_pending_operation_is_read_back_until_the_caller_says_yes() -> None:
    m = machine()
    m.state.tool_records.append(
        ToolRecord(name="book", ok=True, pending=True, data={"slot": "16:30"})
    )
    lines = "\n".join(m.context_lines())
    assert "book is waiting for the caller's explicit yes" in lines
    assert "awaiting the caller's yes: book(slot=16:30)" in lines


def test_a_corrected_reply_is_reported_once_and_housekeeping_is_not() -> None:
    m = machine()
    hits = [Hit("G-FACT", Action.REWRITE), Hit("G-DISC", Action.REWRITE)]
    m.commit_reply(ReplyState(view=m.view, hits=hits), interrupted=False)
    assert m.state.last_corrections == ("G-FACT",)
    assert "corrected by code (G-FACT)" in "\n".join(m.context_lines())
    m.commit_reply(ReplyState(view=m.view), interrupted=False)
    assert m.state.last_corrections == ()


# --- drift harness ------------------------------------------------------------------------------


def test_only_the_append_only_context_is_both_accurate_and_cached() -> None:
    data = drift.report(turns=40)
    naive, sliding, folding = (data[k] for k in ("naive", "sliding_window", "append_only_folding"))
    assert naive["accuracy_by_turn"]["1-10"] == 1.0 and naive["accuracy_by_turn"]["31-40"] == 0.0
    # The slot taken mid-call is wrong at once: the pinned prompt still has the old one.
    assert naive["first_wrong_turn"] == 15
    assert set(sliding["accuracy_by_turn"].values()) == {1.0}
    assert set(folding["accuracy_by_turn"].values()) == {1.0}
    assert folding["cached_share"] >= sliding["cached_share"] + 0.3
    assert folding["uncached_chars_per_turn"] < sliding["uncached_chars_per_turn"] / 2


def test_the_append_only_prompt_stays_bounded_while_the_naive_one_grows() -> None:
    short, long = drift.report(turns=40), drift.report(turns=80)
    assert long["naive"]["last_prompt_chars"] > 1.8 * short["naive"]["last_prompt_chars"]
    bounded = long["append_only_folding"]["last_prompt_chars"]
    assert bounded < 1.3 * short["append_only_folding"]["last_prompt_chars"]


def test_naive_repeats_its_own_wrong_answer() -> None:
    outcome = drift.run(drift.naive, drift.windowed_model(drift.DEFAULT_ATTENTION), turns=24)
    slot = [a for a in outcome.answers if a.topic == "slot" and a.turn > drift.SLOT_TAKEN_AT]
    assert slot and all(drift.SLOT_BEFORE in a.said for a in slot)


def test_cli_writes_the_report(tmp_path: Path) -> None:
    out = tmp_path / "drift.json"
    assert drift.main(["--turns", "12", "--out", str(out)]) == 0
    assert out.exists()


def test_a_system_note_mid_call_stays_in_place() -> None:
    note = ChatMessage("system", "Система записи: 15:00 занято")
    messages = [*call(2), note, ChatMessage("user", "а когда тогда?")]
    window = build_context(messages, TURN)
    assert plain(window[:2]) == [("system", "base prompt"), ("system", CONTEXT_PROTOCOL)]
    assert plain(window[-3:-1]) == plain([note, ChatMessage("user", "а когда тогда?")])


def test_a_confirmed_operation_takes_over_its_read_back_and_closes_it() -> None:
    m = machine()
    readback = "чистка в пятницу в 15:30, 4500 рублей"
    m.state.tool_records.append(
        ToolRecord(
            name="create_booking",
            ok=True,
            pending=True,
            data={"needs_confirmation": True, "readback": readback},
        )
    )
    assert "waiting for the caller's explicit yes" in m.stage()
    # What the booking tool really returns once the caller said yes: a flag and an id.
    m.state.tool_records.append(
        ToolRecord(name="create_booking", ok=True, operation_id="ext-1", data={"confirmed": True})
    )
    m.state.confirmed_operations["booking"] = "ext-1"
    lines = "\n".join(m.context_lines())
    assert f"done: create_booking(confirmed=True, readback={readback}), operation ext-1" in lines
    assert "awaiting the caller's yes" not in lines
    assert "waiting for the caller's explicit yes" not in lines
    assert m.stage().startswith("the request is done")


def test_a_failed_confirmation_leaves_the_read_back_open() -> None:
    m = machine()
    m.state.tool_records.append(
        ToolRecord(name="create_booking", ok=True, pending=True, data={"readback": "15:30"})
    )
    m.state.tool_records.append(ToolRecord(name="create_booking", ok=False, error="timeout"))
    lines = "\n".join(m.context_lines())
    assert "awaiting the caller's yes: create_booking(readback=15:30)" in lines
    assert "done:" not in lines


def test_a_read_has_no_operation_and_is_not_done() -> None:
    m = machine()
    m.state.tool_records.append(ToolRecord(name="lookup", ok=True, data={"slot": "13:00"}))
    assert "done:" not in "\n".join(m.context_lines())
