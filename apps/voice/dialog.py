"""One call's dialog: the code-owned machine and guardrail behind the Pipecat pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg_pool import ConnectionPool

from apps.voice.extensions import extension_for
from apps.voice.store import CallRef, create_work_request
from apps.voice.tools import DatabaseUnavailable
from core.db.tenant import tenant_transaction
from core.dialog.context import TurnContext, build_context
from core.dialog.gateway import ToolGateway, ToolHandler, ToolResult, ToolUnavailable
from core.dialog.machine import DialogMachine, TurnPlan
from core.dialog.state import EscalationCause
from core.guardrail.engine import GuardrailEngine, as_pipeline_guardrail
from core.guardrail.facts import FactKind, FactSnapshot, StaticFacts
from core.guardrail.models import Action, Hit, ReplyState
from core.integrations.facts import CacheFactSource
from core.integrations.jobs import AdapterFactory
from core.integrations.models import BookingAdapter
from core.integrations.tools import BookingCall, BookingDesk
from core.outbound.content import is_opt_out, service_call_guard
from core.packs.extension import CallContext, CallExtension, FileRequest, WorkRequest
from core.packs.loader import guardrail_config
from core.packs.repository import PackNotConfigured, active_manifest
from core.packs.schema import CALLER_ID_FACTOR, ArgSpec, PackManifest, ToolSpec
from core.providers.base import ChatMessage, ProviderError, ToolCall
from core.qa.call_source import facts_from_snapshot
from core.qa.schemas import Fact

REGEN_BUDGET_SECONDS = 0.5
MAX_REGENERATIONS = 1
IDENTIFY_TOOL = "identify_caller"


@dataclass
class CallDialog:
    """Owns the reply in progress. A Pipecat processor never touches the machine directly."""

    machine: DialogMachine
    facts: list[Fact] = field(default_factory=list)
    reply: ReplyState | None = None
    hits: list[Hit] = field(default_factory=list)
    gateway: ToolGateway | None = None
    extension: CallExtension | None = None
    desk: BookingDesk | None = None
    service_call: bool = False
    system_suffix: str = ""
    # Facts as of now, read every turn; the pinned `facts` are the fallback.
    fresh_facts: Callable[[], list[Fact]] | None = None
    _opening_ids: list[str] = field(default_factory=list)
    _forget_tool: Callable[[str], None] | None = None
    _regenerations: int = 0
    _begun_at: float = 0.0
    # Replies the model finished but the transport has not played, by their end frame's id.
    _awaiting_playback: dict[int, ReplyState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        guard = as_pipeline_guardrail(self.machine.engine, self.current)
        self._guard = service_call_guard(guard) if self.service_call else guard

    @property
    def owns_disclosures(self) -> bool:
        return bool(self.machine.state.required_disclosures)

    def bind_tools(self, forget: Callable[[str], None]) -> None:
        self._forget_tool = forget

    def current(self) -> ReplyState:
        if self.reply is None:
            self.reply = self.machine.begin_reply()
        return self.reply

    def begin(self) -> None:
        self.reply = self.machine.begin_reply()
        self._regenerations = 0
        self._begun_at = time.monotonic()

    def context(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """The window the model sees this turn (core.dialog.context)."""
        facts = self.facts
        if self.fresh_facts is not None:
            # On a database error the pinned snapshot stays; the guardrail checks against it.
            with contextlib.suppress(psycopg.Error):
                facts = self.fresh_facts()
        return build_context(messages, TurnContext(self.machine.context_lines(), facts))

    def guard(self, fragment: str) -> str:
        return self._guard(fragment)

    def stopped(self) -> bool:
        return self.reply is not None and self.reply.stopped

    def _listeners(self) -> list[CallExtension | BookingDesk]:
        return [x for x in (self.extension, self.desk) if x is not None]

    def _commit(self, reply: ReplyState, *, interrupted: bool) -> None:
        self.machine.commit_reply(reply, interrupted=interrupted)
        self.hits.extend(reply.hits)
        for listener in self._listeners():
            listener.note_bot(reply.text, interrupted=interrupted)

    def generated(self, end_id: int) -> None:
        """The model finished this reply. Whether the caller heard it is not known yet."""
        if self.reply is not None:
            self._awaiting_playback[end_id] = self.reply
            self.reply = None

    def played(self, end_id: int) -> None:
        """The transport played the reply to its end, so the caller has heard all of it."""
        reply = self._awaiting_playback.pop(end_id, None)
        if reply is not None:
            self._commit(reply, interrupted=False)

    def finish(self, *, interrupted: bool) -> None:
        """Close every reply still open, for example on a barge-in or at the end of the call."""
        replies = list(self._awaiting_playback.values())
        self._awaiting_playback.clear()
        if self.reply is not None:
            replies.append(self.reply)
            self.reply = None
        for reply in replies:
            self._commit(reply, interrupted=interrupted)

    def claim_regeneration(self) -> str | None:
        """Rule ids to regenerate for, or None when the retry budget is spent."""
        reply = self.reply
        if reply is None or not reply.replaced or self._regenerations >= MAX_REGENERATIONS:
            return None
        if time.monotonic() - self._begun_at > REGEN_BUDGET_SECONDS:
            return None
        self._regenerations += 1
        return ",".join(hit.rule_id for hit in reply.hits if hit.action is Action.REPLACE)

    def restart_reply(self) -> None:
        """The replaced attempt was never heard: forget it and keep only its hits for the log."""
        if self.reply is not None:
            self.hits.extend(self.reply.hits)
        self.reply = self.machine.begin_reply()

    def mask_partial(self, text: str) -> str:
        return text if self.extension is None else self.extension.mask(text)

    def plan(self, utterance: str) -> TurnPlan:
        screen = self.extension.screen(utterance) if self.extension is not None else None
        heard = utterance if screen is None else screen.text
        plan = self.machine.on_caller(heard)
        self.hits.extend(plan.hits)
        for listener in self._listeners():
            listener.note_caller(heard)
        if (
            self.service_call
            and plan.cause is not EscalationCause.EMERGENCY
            and is_opt_out(heard)
        ):
            return replace(plan, opt_out=True, canned_reply=None, model_input=None, heard=heard)
        if (
            screen is not None
            and screen.stopped
            and plan.canned_reply is None
            and not plan.transfer.transfer
        ):
            return replace(plan, canned_reply=screen.phrase, model_input=None, heard=heard)
        return replace(plan, heard=heard)

    def start_opening(self) -> str:
        """The disclosures owed at the start. They count once the caller has heard them."""
        text, self._opening_ids = self.machine.opening_disclosures()
        return text

    def opening_played(self, *, interrupted: bool) -> None:
        ids, self._opening_ids = self._opening_ids, []
        if ids:
            self.machine.commit_disclosures(ids, interrupted=interrupted)

    async def run_tool(self, call: ToolCall, key: str) -> str:
        """Run a model's tool call through the gateway (AR-3). The result is for the model."""
        if self.gateway is None:
            raise ProviderError("tool.unavailable")
        try:
            record = await self.gateway.call(self.machine.state, call.name, call.arguments)
        except ToolUnavailable as error:
            raise DatabaseUnavailable from error
        # A read may change during the call; only a finished write is kept for its key.
        rerunnable = not record.ok or record.pending or self.gateway.is_read(call.name)
        if rerunnable and self._forget_tool is not None:
            self._forget_tool(key)
        return json.dumps(
            {"ok": record.ok, "error": record.error, "data": dict(record.data)},
            ensure_ascii=False,
            default=str,
        )


@dataclass(frozen=True)
class CallWiring:
    """What a live call needs beyond its dialog. Tests build the dialog without it."""

    pool: ConnectionPool
    ref: CallRef
    service_call: bool = False
    card: Mapping[str, str] = field(default_factory=dict)
    caller_phone: str | None = None
    provider: str | None = None
    adapter: BookingAdapter | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


def _identify_tool(manifest: PackManifest) -> ToolSpec:
    return ToolSpec(
        name=IDENTIFY_TOOL,
        description="Check the factors the caller stated against their record",
        args={
            factor: ArgSpec(type="string", required=False)
            for factor in manifest.identification.factors
            if factor != CALLER_ID_FACTOR
        },
    )


def _identify_handler(machine: DialogMachine, wiring: CallWiring) -> ToolHandler:
    card = dict(wiring.card)

    async def identify(args: Mapping[str, object], key: str) -> ToolResult:
        stated = {name: str(value) for name, value in args.items() if value is not None}
        matched = machine.identify(stated, card, caller_id_matched=bool(card))
        return ToolResult(data={"identified": matched})

    return identify


def _pack_prompt(manifest: PackManifest) -> str:
    """The pack's own role and script for the model, if it has one."""
    return f"\n{manifest.instructions.strip()}\n" if manifest.instructions.strip() else ""


def _tools_prompt(tools: list[ToolSpec]) -> str:
    """The tools the model may call, rendered into the system prompt."""
    lines = [
        f"- {tool.name}: {tool.description} "
        f"({', '.join(f'{name}: {arg.type}' for name, arg in tool.args.items())})"
        for tool in tools
    ]
    return "\nДоступные инструменты:\n" + "\n".join(lines) if lines else ""


def _file_request(wiring: CallWiring) -> FileRequest:
    async def write(request: WorkRequest) -> str:
        def run() -> str:
            try:
                with wiring.pool.connection() as conn:
                    return create_work_request(conn, wiring.ref, request)
            except psycopg.OperationalError as error:
                raise ToolUnavailable from error

        return await asyncio.to_thread(run)

    return write


def build_dialog(
    manifest: PackManifest,
    call_id: UUID,
    snapshot: FactSnapshot,
    settings: dict[str, object],
    timezone: ZoneInfo,
    *,
    wiring: CallWiring | None = None,
) -> CallDialog:
    extension: CallExtension | None = None
    desk: BookingDesk | None = None
    gateway: ToolGateway | None = None
    tools = list(manifest.tools)
    if wiring is not None:
        context = CallContext(
            call_id=call_id,
            tenant_id=wiring.ref.tenant_id,
            location_id=wiring.ref.location_id,
            settings=settings,
            snapshot=snapshot,
            file_request=_file_request(wiring),
            now=wiring.clock,
        )
        extension = extension_for(manifest.id, context)
        tools = [*tools, _identify_tool(manifest)]
    facts = (extension.fact_source() if extension is not None else None) or StaticFacts(snapshot)
    engine = GuardrailEngine(guardrail_config(manifest, settings), facts)
    machine = DialogMachine(manifest, str(call_id), engine)
    if wiring is not None and extension is not None:
        desk = BookingDesk(
            BookingCall(
                pool=wiring.pool,
                tenant_id=wiring.ref.tenant_id,
                location_id=wiring.ref.location_id,
                call_id=call_id,
                provider=wiring.provider,
                adapter=extension.booking_adapter(wiring.adapter),
                timezone=timezone,
                caller_phone=wiring.caller_phone,
                caller_name=wiring.card.get("full_name", ""),
                now=wiring.clock,
            )
        )
        handlers: dict[str, ToolHandler] = {
            **desk.handlers(),
            **extension.handlers(),
            IDENTIFY_TOOL: _identify_handler(machine, wiring),
        }
        gateway = ToolGateway(tools, handlers)
    return CallDialog(
        machine,
        facts=facts_from_snapshot(snapshot, timezone),
        fresh_facts=lambda: facts_from_snapshot(facts.snapshot(), timezone),
        gateway=gateway,
        extension=extension,
        desk=desk,
        service_call=wiring.service_call if wiring is not None else False,
        system_suffix=_pack_prompt(manifest) + _tools_prompt(tools),
    )


def _read_snapshot(
    conn: psycopg.Connection, tenant_id: UUID, manifest: PackManifest
) -> tuple[str | None, FactSnapshot]:
    row = conn.execute(
        "SELECT provider FROM integration_sync_state WHERE tenant_id = %s AND scope = 'catalog' "
        "ORDER BY synced_at DESC LIMIT 1",
        (tenant_id,),
    ).fetchone()
    if row is None:
        # No synced data: every factual claim is refused, which is the safe outcome (VR-2).
        return None, FactSnapshot()
    ages = manifest.max_age()
    provider = str(row[0])
    return provider, CacheFactSource(
        conn,
        tenant_id,
        provider,
        catalog_max_age=ages[FactKind.PRICE],
        slots_max_age=ages[FactKind.AVAILABILITY],
    ).snapshot()


def _caller_card(conn: psycopg.Connection, ref: CallRef) -> tuple[str | None, dict[str, str]]:
    """The caller's phone and the identification card we hold for them."""
    row = conn.execute(
        "SELECT cu.phone, cu.name FROM calls c "
        "JOIN customers cu ON cu.tenant_id = c.tenant_id AND cu.id = c.customer_id "
        "WHERE c.id = %s AND c.started_at = %s",
        (ref.call_id, ref.started_at),
    ).fetchone()
    if row is None:
        return None, {}
    card = {"full_name": str(row[1])} if row[1] else {}
    return str(row[0]), card


def load_call_dialog(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    timezone: str,
    *,
    ref: CallRef | None = None,
    pool: ConnectionPool | None = None,
    adapters: AdapterFactory | None = None,
) -> CallDialog:
    """Pin the tenant's active pack and its facts for the whole call."""
    wiring: CallWiring | None = None
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT pack_id, settings FROM tenant_pack_config ORDER BY pack_id LIMIT 1"
        ).fetchone()
        if row is None:
            raise PackNotConfigured("no_active_pack")
        manifest = active_manifest(conn, tenant_id, str(row[0]))
        provider, snapshot = _read_snapshot(conn, tenant_id, manifest)
        if ref is not None and pool is not None:
            phone, card = _caller_card(conn, ref)
            adapter = None if adapters is None or provider is None else adapters(
                conn, tenant_id, provider
            )
            wiring = CallWiring(
                pool=pool,
                ref=ref,
                service_call=ref.attempt_id is not None,
                card=card,
                caller_phone=phone,
                provider=provider,
                adapter=adapter,
            )
    return build_dialog(
        manifest, call_id, snapshot, dict(row[1]), ZoneInfo(timezone), wiring=wiring
    )
