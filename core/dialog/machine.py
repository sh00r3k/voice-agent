"""The dialog state machine. Every transfer decision is made here, by code (AR-2)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any
from uuid import UUID

from core.dialog.input_guard import InputKind, as_data, classify
from core.dialog.state import DialogState, EscalationCause, Phase, ToolRecord
from core.guardrail.engine import GuardrailEngine
from core.guardrail.models import Action, Hit, ReplyState
from core.guardrail.normalize import find_dates, fold
from core.packs.schema import CALLER_ID_FACTOR, PackManifest
from core.transfer import TransferDecision, TransferReason, decide_transfer

log = logging.getLogger("core.dialog")

_DISSATISFIED = re.compile(
    r"\b(?:вы\s+не\s+(?:поняли|понимаете|ответили)|не\s+то|я\s+же\s+сказал\w*|"
    r"уже\s+говорил\w*|вы\s+меня\s+не\s+слышите|опять\s+то\s+же)\b"
)

_CAUSE_REASON = {
    EscalationCause.CALLER_REQUEST: TransferReason.CALLER_REQUEST,
    EscalationCause.EMERGENCY: TransferReason.EMERGENCY,
    EscalationCause.UNRESOLVED_LOOP: TransferReason.UNRESOLVED_LOOP,
    EscalationCause.ROUTING_RULE: TransferReason.ROUTING_RULE,
}


@dataclass(frozen=True)
class TurnPlan:
    """What the machine decided about one caller utterance."""

    transfer: TransferDecision
    cause: EscalationCause | None = None
    canned_reply: str | None = None
    model_input: str | None = None
    input_kind: InputKind = InputKind.NORMAL
    hits: tuple[Hit, ...] = ()
    heard: str | None = None  # The caller's words as they may be stored, when screened.
    opt_out: bool = False


def _normalize_factor(name: str, value: str) -> str:
    if "date" in name or "birth" in name:
        mentions = find_dates(value, date(2100, 1, 1))
        if mentions:
            return mentions[0].value.isoformat()
    return re.sub(r"\s+", " ", fold(value)).strip()


def _call(name: str, data: Mapping[str, Any]) -> str:
    details = ", ".join(f"{k}={v}" for k, v in sorted(data.items()))
    return f"{name}({details})"


@dataclass(frozen=True)
class _Done:
    record: ToolRecord
    details: Mapping[str, Any]  # what was read back before the yes, then the outcome


def _operations(records: Sequence[ToolRecord]) -> tuple[list[_Done], list[ToolRecord]]:
    """(operations done, operations still waiting for the caller's yes).

    A tool first answers with a pending read-back, and the same tool's later final answer
    closes it. The final answer carries flags only ("confirmed"), so it takes over the
    read-back's details: once the history folds, they are nowhere else the model can see.
    """
    done: list[_Done] = []
    waiting: list[ToolRecord] = []
    for record in records:
        if record.pending:
            waiting.append(record)
            continue
        if not record.ok:
            continue  # a failure closes nothing: the read-back still stands
        readback = next((w for w in reversed(waiting) if w.name == record.name), None)
        waiting = [w for w in waiting if w.name != record.name]
        if record.operation_id:
            base = {} if readback is None else readback.data
            details = {k: v for k, v in base.items() if k != "needs_confirmation"}
            done.append(_Done(record, {**details, **record.data}))
    return done, waiting


class DialogMachine:
    def __init__(
        self,
        manifest: PackManifest,
        call_id: str,
        engine: GuardrailEngine,
        *,
        recording_enabled: bool | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.manifest = manifest
        self.engine = engine
        recording = (
            manifest.recording_policy.enabled if recording_enabled is None else recording_enabled
        )
        self.state = DialogState(
            call_id=call_id,
            required_disclosures={
                d.id: d.text for d in manifest.disclosures if recording or not d.when_recording
            },
        )
        self._on_event = on_event
        self._emergency = [re.compile(fold(p)) for p in manifest.caller_rules.emergency]
        self._routing = [re.compile(fold(p)) for p in manifest.caller_rules.transfer]

    @property
    def view(self) -> _StateView:
        return _StateView(self.state)

    def _event(self, name: str) -> None:
        log.info(name, extra=_call_extra(self.state.call_id))
        if self._on_event is not None:
            self._on_event(name)

    def opening_disclosures(self) -> tuple[str, list[str]]:
        """Text the call opens with. Marked spoken only by `commit_disclosures`."""
        pending = self.state.pending_disclosures
        return " ".join(pending.values()), list(pending)

    def commit_disclosures(self, ids: list[str], *, interrupted: bool) -> None:
        """An interrupted disclosure was not delivered, so it stays pending."""
        if not interrupted:
            self.state.spoken_disclosures.update(ids)

    def on_caller(self, utterance: str) -> TurnPlan:
        verdict = classify(utterance)
        self.state.history.append(("caller", utterance))
        folded = fold(utterance)

        if verdict.kind is InputKind.EMERGENCY or any(p.search(folded) for p in self._emergency):
            return self._escalate(
                EscalationCause.EMERGENCY, self.engine.phrase("emergency"), verdict.kind
            )
        if any(p.search(folded) for p in self._routing):
            return self._escalate(
                EscalationCause.ROUTING_RULE, self.engine.phrase("transfer"), verdict.kind
            )
        human = decide_transfer(utterance)
        if human.transfer:
            return self._escalate(
                EscalationCause.CALLER_REQUEST, self.engine.phrase("transfer"), verdict.kind
            )

        hits: tuple[Hit, ...] = ()
        if verdict.kind is InputKind.INJECTION:
            self._event("dialog.input.injection")
            hits = (Hit("G-INJECT", Action.ALLOW),)
        self._track_unresolved(utterance)
        if self.state.unresolved_streak >= self.manifest.escalation.max_unresolved:
            return self._escalate(
                EscalationCause.UNRESOLVED_LOOP, self.engine.phrase("transfer"), verdict.kind
            )
        if verdict.kind is InputKind.MEDICAL_QUESTION:
            return TurnPlan(
                TransferDecision(False),
                canned_reply=self.engine.phrase("medical"),
                input_kind=verdict.kind,
            )
        if verdict.kind is InputKind.LEGAL_QUESTION:
            return TurnPlan(
                TransferDecision(False),
                canned_reply=self.engine.phrase("legal"),
                input_kind=verdict.kind,
            )
        return TurnPlan(
            TransferDecision(False), model_input=as_data(utterance), input_kind=verdict.kind,
            hits=hits,
        )  # fmt: skip

    def _track_unresolved(self, utterance: str) -> None:
        dissatisfied = _DISSATISFIED.search(fold(utterance)) is not None
        # A caller's turn can arrive as several utterances; each reply counts once.
        if not self.state.reply_since_caller and not dissatisfied:
            return
        self.state.reply_since_caller = False
        if self.state.last_reply_unresolved or dissatisfied:
            self.state.unresolved_streak += 1
        else:
            self.state.unresolved_streak = 0

    def _escalate(self, cause: EscalationCause, phrase: str, kind: InputKind) -> TurnPlan:
        self.state.escalation = cause
        self.state.phase = Phase.TRANSFERRING
        self._event(f"dialog.transfer.{cause.value}")
        return TurnPlan(
            TransferDecision(True, _CAUSE_REASON[cause]),
            cause=cause,
            canned_reply=phrase,
            input_kind=kind,
        )

    def stage(self) -> str:
        """Where the call is, derived from code-owned state; the model is told every turn."""
        state = self.state
        if state.escalation is not None:
            return "transferring to a person: say so briefly, do not start new topics"
        _, pending = _operations(state.tool_records)
        if pending:
            return (
                f"{pending[-1].name} is waiting for the caller's explicit yes: read the details "
                "back, nothing is done until they confirm"
            )
        if state.confirmed_operations:
            return "the request is done: answer what is left and close the call"
        if not state.identified:
            return "find out what the caller needs; identify them before any personal detail"
        return "caller identified: collect what the request needs, then offer and confirm"

    def context_lines(self) -> list[str]:
        """The state the model reads every turn. Code writes it; the model never does."""
        state = self.state
        lines = [
            f"stage: {self.stage()}",
            f"caller identified: {'yes' if state.identified else 'no'}",
        ]
        if state.confirmed_operations:
            done = ", ".join(sorted(state.confirmed_operations))
            lines.append(f"confirmed in the client's system: {done}")
        completed, waiting = _operations(state.tool_records)
        for op in completed[-2:]:
            call = _call(op.record.name, op.details)
            lines.append(f"done: {call}, operation {op.record.operation_id}")
        for record in waiting[-2:]:
            lines.append(f"awaiting the caller's yes: {_call(record.name, record.data)}")
        if state.pending_disclosures:
            lines.append("disclosures still owed: " + ", ".join(sorted(state.pending_disclosures)))
        failed = sorted({r.name for r in state.tool_records[-3:] if not r.ok})
        if failed:
            lines.append("recent tool failures, do not claim success: " + ", ".join(failed))
        if state.last_corrections:
            rules = ", ".join(state.last_corrections)
            lines.append(
                f"your previous reply was corrected by code ({rules}): do not repeat what was "
                "corrected, use the facts block"
            )
        if state.escalation is not None:
            lines.append(f"transfer to a person decided: {state.escalation.value}")
        return lines

    def begin_reply(self) -> ReplyState:
        return ReplyState(view=self.view)

    def commit_reply(self, reply: ReplyState, *, interrupted: bool) -> None:
        """Keep what the caller heard. A service named here is not carried into the next reply."""
        self.state.history.append(("bot", reply.text))
        self.state.last_corrections = tuple(
            dict.fromkeys(
                h.rule_id
                for h in reply.hits
                if h.action is not Action.ALLOW and h.rule_id not in _HOUSEKEEPING_RULES
            )
        )
        self.state.last_reply_unresolved = reply.replaced
        self.state.reply_since_caller = True
        self.commit_disclosures(reply.disclosures_included, interrupted=interrupted)

    def identify(
        self, stated: Mapping[str, str], card: Mapping[str, str], *, caller_id_matched: bool
    ) -> bool:
        """Compare stated factors with the card. Caller ID alone never identifies anyone."""
        method = self.manifest.identification
        matched = {
            name
            for name in method.factors
            if name != CALLER_ID_FACTOR
            and name in stated
            and name in card
            and _normalize_factor(name, stated[name]) == _normalize_factor(name, card[name])
        }
        if caller_id_matched and CALLER_ID_FACTOR in method.factors:
            matched.add(CALLER_ID_FACTOR)
        self.state.identity_factors = frozenset(matched)
        spoken_factors = matched - {CALLER_ID_FACTOR}
        self.state.identified = len(matched) >= method.min_factors and bool(spoken_factors)
        return self.state.identified


@dataclass(frozen=True)
class _StateView:
    """Read-only window on the dialog state for the guardrail."""

    _state: DialogState

    @property
    def identified(self) -> bool:
        return self._state.identified

    @property
    def confirmed_operations(self) -> Mapping[str, str]:
        return self._state.confirmed_operations

    @property
    def pending_disclosures(self) -> Mapping[str, str]:
        return self._state.pending_disclosures

    @property
    def transfer_decided(self) -> bool:
        return self._state.transfer_decided


# Rewrites that are not the model's mistake: a disclosure prefix, style trimming.
_HOUSEKEEPING_RULES = frozenset({"G-DISC", "G-STYLE"})


def _call_extra(call_id: str) -> dict[str, str]:
    try:
        return {"call_id": str(UUID(call_id))}
    except ValueError:
        return {}
