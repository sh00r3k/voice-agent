"""The only way to a side effect (AR-3). The model cannot call what state does not allow."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError, create_model

from core.dialog.state import DialogState, Phase, ToolRecord
from core.packs.schema import ArgSpec, ToolSpec

log = logging.getLogger("core.dialog.gateway")

_PY_TYPES: dict[str, Any] = {"string": str, "integer": int, "boolean": bool}
# One operation per kind per call. A cancel or a move is scoped by what it targets instead.
_ONE_PER_CALL = frozenset({"booking", "order", "intake"})


@dataclass(frozen=True)
class ToolResult:
    data: Mapping[str, Any] = field(default_factory=dict)
    operation_id: str | None = None
    pending: bool = False  # Not final: the same call may be made again, for example after a yes.


ToolHandler = Callable[[Mapping[str, Any], str], Awaitable[ToolResult]]
AuditSink = Callable[[str, str, bool, str | None], None]


class ToolUnavailable(RuntimeError):
    """The tool's data store cannot be reached. Nothing can be promised to the caller."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _arg_type(arg: ArgSpec) -> Any:
    if arg.type == "string" and arg.max_length is not None:
        return Annotated[str, StringConstraints(max_length=arg.max_length)]
    return _PY_TYPES[arg.type]


def _args_model(spec: ToolSpec) -> type[BaseModel]:
    fields: dict[str, Any] = {
        name: (
            _arg_type(arg) if arg.required else _arg_type(arg) | None,
            ... if arg.required else None,
        )
        for name, arg in spec.args.items()
    }
    return create_model(f"Args_{spec.name}", __base__=_Strict, **fields)


class ToolGateway:
    def __init__(
        self,
        tools: list[ToolSpec],
        handlers: Mapping[str, ToolHandler],
        audit: AuditSink | None = None,
    ) -> None:
        self._specs = {tool.name: tool for tool in tools}
        self._models = {tool.name: _args_model(tool) for tool in tools}
        self._handlers = handlers
        self._audit = audit

    @property
    def specs(self) -> list[ToolSpec]:
        """The tools this call offers, for the model's tool definitions."""
        return list(self._specs.values())

    def is_read(self, name: str) -> bool:
        spec = self._specs.get(name)
        return spec is not None and not spec.side_effect

    def _reject(self, state: DialogState, name: str, error: str) -> ToolRecord:
        record = ToolRecord(name=name, ok=False, error=error)
        state.tool_records.append(record)
        self._record_audit(state, name, False, error)
        return record

    def _record_audit(
        self, state: DialogState, name: str, ok: bool, error: str | None
    ) -> None:
        log.info("dialog.tool_call", extra={"error_code": error} if error else {})
        if self._audit is not None:
            self._audit(state.call_id, name, ok, error)

    async def call(
        self, state: DialogState, name: str, args: Mapping[str, Any]
    ) -> ToolRecord:
        """Validate, execute once and always store the result in the dialog state."""
        spec = self._specs.get(name)
        if spec is None:
            return self._reject(state, name, "tool.unknown")
        if state.phase is not Phase.ACTIVE:
            return self._reject(state, name, "tool.bad_state")
        if spec.requires_identification and not state.identified:
            return self._reject(state, name, "tool.not_identified")
        try:
            validated = self._models[name].model_validate(dict(args)).model_dump()
        except ValidationError:
            return self._reject(state, name, "tool.bad_args")
        handler = self._handlers.get(name)
        if handler is None:
            return self._reject(state, name, "tool.no_handler")

        key = self._idempotency_key(state, spec, validated)
        if spec.side_effect and key in state.idempotent_results:
            return state.idempotent_results[key]
        try:
            result = await handler(validated, key)
        except ToolUnavailable:
            self._reject(state, name, "tool.unavailable")
            raise
        except Exception:
            log.exception("dialog.tool_failed", extra={"error_code": "tool.failed"})
            return self._reject(state, name, "tool.failed")

        record = ToolRecord(
            name=name,
            ok=True,
            operation_id=result.operation_id,
            data=dict(result.data),
            pending=result.pending,
        )
        state.tool_records.append(record)
        if spec.side_effect and not result.pending:
            state.idempotent_results[key] = record
        if spec.confirms is not None and result.operation_id is not None:
            state.confirmed_operations[spec.confirms] = result.operation_id
        self._record_audit(state, name, True, None)
        return record

    @staticmethod
    def _idempotency_key(state: DialogState, spec: ToolSpec, args: Mapping[str, Any]) -> str:
        """One confirmed operation per kind per call, however the model rephrases the args."""
        if spec.confirms in _ONE_PER_CALL:
            scope: str = str(spec.confirms)
        else:
            scope = json.dumps(args, sort_keys=True, ensure_ascii=False)
        raw = f"{state.call_id}|{spec.name}|{scope}"
        return hashlib.sha256(raw.encode()).hexdigest()
