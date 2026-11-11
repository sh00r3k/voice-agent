"""Turns `create_intake` into a console request: contact, topic and the promised term."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.dialog.gateway import ToolHandler, ToolResult
from core.guardrail.normalize import find_phones, fold
from core.packs.extension import CallContext, CallExtension, WorkRequest


class IntakeRejected(Exception):
    """A refusal with a stable code. The gateway turns it into a failed, retriable call."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class IntakeExtension(CallExtension):
    def handlers(self) -> Mapping[str, ToolHandler]:
        return {"create_intake": self._create}

    async def _create(self, args: Mapping[str, Any], key: str) -> ToolResult:
        promised = str(args["callback_promised"]).strip()
        configured = self.context.settings.get("callback_deadline")
        # The term told to the caller must be the one the client set, never the model's own.
        if not isinstance(configured, str) or not configured.strip():
            raise IntakeRejected("intake.no_deadline")
        if fold(promised) != fold(configured.strip()):
            raise IntakeRejected("intake.deadline_mismatch")
        phones = find_phones(str(args["contact_phone"]))
        if not phones:
            raise IntakeRejected("intake.bad_contact")
        urgent = args.get("urgent") is True
        operation = await self.context.file_request(
            WorkRequest(
                kind="intake",
                reason="intake.urgent" if urgent else "intake.new",
                contact_phone=phones[0].e164,
                topic=str(args["topic"]),
                dedupe_key=key,
                contact_name=str(args["contact_name"]) if args.get("contact_name") else None,
                callback_promised=promised,
                urgent=urgent,
            )
        )
        return ToolResult(
            data={"created": True, "callback_promised": promised}, operation_id=operation
        )


def build(context: CallContext) -> IntakeExtension:
    return IntakeExtension(context)
