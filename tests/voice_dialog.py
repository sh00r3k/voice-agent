"""Doubles for tests of the voice runtime that are not about the guardrail itself."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

from apps.voice.dialog import CallDialog
from core.dialog.machine import DialogMachine
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import FactSnapshot, StaticFacts
from core.packs.loader import guardrail_config, load_pack

REFERENCE = load_pack(Path(__file__).parent.parent / "packs" / "reference")


class PermissiveDialog(CallDialog):
    """Real machine and turn plans, with a stand-in for the fragment check."""

    check: Callable[[str], str] = staticmethod(str)  # type: ignore[assignment]

    def guard(self, fragment: str) -> str:
        return self.check(fragment)


def permissive_dialog(check: Callable[[str], str] = str) -> PermissiveDialog:
    manifest = REFERENCE.model_copy(update={"disclosures": []})
    engine = GuardrailEngine(guardrail_config(manifest), StaticFacts(FactSnapshot()))
    dialog = PermissiveDialog(DialogMachine(manifest, str(uuid.uuid4()), engine))
    dialog.check = staticmethod(check)  # type: ignore[method-assign,assignment]
    return dialog
