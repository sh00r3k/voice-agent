"""Load the YAML data files (rubric, compliance rules, triage policy) and the mock CRM."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from callqa.schemas import PolicyRecord

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.environ.get("CALLQA_CONFIG_DIR", ROOT / "config"))
CRM_PATH = Path(os.environ.get("CALLQA_CRM_PATH", ROOT / "data" / "crm" / "policies.json"))


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


@dataclass(frozen=True)
class Settings:
    rubric: dict[str, Any]
    rules: dict[str, Any]
    triage: dict[str, Any]
    error_codes: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def stage_max(self) -> dict[str, int]:
        return {k: int(v["max_score"]) for k, v in self.rubric["stages"].items()}

    def error_title(self, code: str) -> str:
        return self.error_codes.get(code, {}).get("title", code)


@lru_cache(maxsize=4)
def load_settings(config_dir: Path = CONFIG_DIR) -> Settings:
    rubric = _yaml(config_dir / "rubric.yaml")
    return Settings(
        rubric=rubric,
        rules=_yaml(config_dir / "compliance_rules.yaml"),
        triage=_yaml(config_dir / "triage.yaml"),
        error_codes=rubric.get("error_codes", {}),
    )


class MockCRM:
    """Stand-in for the carrier's policy admin / CRM API (lookup by policy number)."""

    def __init__(self, path: Path = CRM_PATH):
        raw = json.loads(Path(path).read_text())
        self._by_number = {
            p["policy_number"]: PolicyRecord.model_validate(p) for p in raw["policies"]
        }

    def get(self, policy_number: str | None) -> PolicyRecord | None:
        if not policy_number:
            return None
        return self._by_number.get(policy_number.strip().upper().replace(" ", ""))

    def __len__(self) -> int:
        return len(self._by_number)
