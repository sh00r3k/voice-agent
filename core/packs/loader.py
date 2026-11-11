"""Load and validate a pack from disk, and validate tenant settings against it."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from core.guardrail.engine import GuardrailConfig
from core.guardrail.models import DEFAULT_PHRASES
from core.packs.schema import PackManifest


class PackValidationError(ValueError):
    """The pack is rejected. `field` names the offending field."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


class SettingRejected(ValueError):
    """A tenant tried to change something the pack does not allow."""

    def __init__(self, field: str) -> None:
        super().__init__(field)
        self.field = field


def parse_manifest(raw: Mapping[str, Any]) -> PackManifest:
    try:
        return PackManifest.model_validate(dict(raw))
    except ValidationError as error:
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "manifest"
        raise PackValidationError(field, first["msg"]) from error


def load_pack(directory: Path) -> PackManifest:
    path = directory / "pack.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise PackValidationError("pack.yaml", type(error).__name__) from error
    if not isinstance(raw, dict):
        raise PackValidationError("pack.yaml", "not a mapping")
    return parse_manifest(raw)


def manifest_digest(manifest: PackManifest) -> str:
    canonical = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


_TYPES: dict[str, type] = {"string": str, "integer": int, "boolean": bool}


def validate_settings(manifest: PackManifest, settings: Mapping[str, Any]) -> None:
    """Allow only declared fields and rules declared customizable."""
    for key, value in settings.items():
        if key.startswith("guardrail."):
            rule_id = key.removeprefix("guardrail.")
            rule = manifest.guardrail.get(rule_id)
            if rule is None or not rule.customizable or not isinstance(value, bool):
                raise SettingRejected(key)
            continue
        spec = manifest.customizable.get(key)
        if spec is None:
            raise SettingRejected(key)
        expected = _TYPES[spec.type]
        if type(value) is not expected:
            raise SettingRejected(key)
        if spec.choices is not None and value not in spec.choices:
            raise SettingRejected(key)


def _callback_deadline(settings: Mapping[str, Any] | None) -> str | None:
    value = (settings or {}).get("callback_deadline")
    return value if isinstance(value, str) and value.strip() else None


def guardrail_config(
    manifest: PackManifest, settings: Mapping[str, Any] | None = None
) -> GuardrailConfig:
    disabled = {
        key.removeprefix("guardrail.")
        for key, value in (settings or {}).items()
        if key.startswith("guardrail.") and value is False
    }
    return GuardrailConfig(
        disabled_rules=frozenset(disabled),
        max_age=manifest.max_age(),
        phrases={**DEFAULT_PHRASES, **manifest.phrases},
        identification_prompt=manifest.identification.prompt,
        work_type=manifest.work_type,
        callback_deadline=_callback_deadline(settings),
        extra_patterns={
            rule_id: rule.extra_patterns
            for rule_id, rule in manifest.guardrail.items()
            if rule.extra_patterns
        },
    )
