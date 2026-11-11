"""Legal blockers as data: the registry decides whether an action is allowed (WR-4).

Pack identifiers live only in the registry file, so the core stays free of industry names.
A missing or malformed registry refuses every action.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "config" / "legal-gates.yaml"
ALL_PACKS = "*"


class Action(StrEnum):
    TENANT_ACTIVATION = "tenant_activation"
    AUDIO_RECORDING = "audio_recording"
    OUTBOUND_LAUNCH = "outbound_launch"
    DOCTOR_SELECTION = "doctor_selection"
    FIRST_PAYMENT = "first_payment"


class Status(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


class LegalGatesUnavailable(RuntimeError):
    """The registry cannot be read, so nothing may be allowed."""


class ActionBlocked(RuntimeError):
    """An open legal blocker forbids the action."""

    def __init__(self, action: Action, gate_ids: tuple[str, ...]) -> None:
        super().__init__(f"{action.value} blocked by {', '.join(gate_ids)}")
        self.action = action
        self.gate_ids = gate_ids


class Block(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Action
    packs: tuple[str, ...]


class Gate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    blocks_text: str
    status: Status
    blocks: tuple[Block, ...]
    closed_on: date | None = None
    lawyer: str | None = None
    conclusion: str | None = None

    @model_validator(mode="after")
    def _closure_is_documented(self) -> Gate:
        if self.status is Status.CLOSED and not (
            self.closed_on and (self.lawyer or "").strip() and (self.conclusion or "").strip()
        ):
            raise ValueError(f"{self.id}: closing needs closed_on, lawyer and conclusion")
        return self


@dataclass(frozen=True)
class Registry:
    gates: tuple[Gate, ...]

    def open_gates(self, action: Action, pack: str) -> tuple[str, ...]:
        return tuple(
            gate.id
            for gate in self.gates
            if gate.status is Status.OPEN
            and any(
                block.action is action and (ALL_PACKS in block.packs or pack in block.packs)
                for block in gate.blocks
            )
        )

    def require_allowed(self, action: Action, pack: str) -> None:
        blocking = self.open_gates(action, pack)
        if blocking:
            raise ActionBlocked(action, blocking)


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        gates = tuple(Gate.model_validate(item) for item in raw["gates"])
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValidationError) as error:
        raise LegalGatesUnavailable(type(error).__name__) from error
    if not gates:
        raise LegalGatesUnavailable("empty registry")
    return Registry(gates)


def require_tenant_activation_allowed(pack: str, path: Path = REGISTRY_PATH) -> None:
    """Call before a tenant starts receiving real calls."""
    load_registry(path).require_allowed(Action.TENANT_ACTIVATION, pack)


def require_audio_recording_allowed(pack: str, path: Path = REGISTRY_PATH) -> None:
    """Call when a setting would turn on audio recording."""
    load_registry(path).require_allowed(Action.AUDIO_RECORDING, pack)
