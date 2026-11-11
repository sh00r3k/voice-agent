"""Pack validation, tenant settings, the Russian regression and the core/pack boundary."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.guardrail.engine import GuardrailEngine
from core.guardrail.models import Action, FragmentResult, ReplyState
from core.packs.loader import (
    PackValidationError,
    SettingRejected,
    guardrail_config,
    load_pack,
    manifest_digest,
    parse_manifest,
    validate_settings,
)
from core.sim.runner import run_regression

ROOT = Path(__file__).parent.parent
PACK_DIR = ROOT / "packs" / "reference"
MANIFEST = load_pack(PACK_DIR)


def raw() -> dict[str, Any]:
    data = yaml.safe_load((PACK_DIR / "pack.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return copy.deepcopy(data)


@pytest.mark.parametrize(
    "field", ["recording_policy", "regression", "tools", "disclosures", "escalation", "work_type"]
)
def test_incomplete_pack_is_rejected_naming_the_field(field: str) -> None:
    data = raw()
    del data[field]
    with pytest.raises(PackValidationError) as error:
        parse_manifest(data)
    assert error.value.field.split(".")[0] == field


def test_pack_without_regression_scenarios_is_rejected() -> None:
    data = raw()
    data["regression"]["scenarios"] = []
    with pytest.raises(PackValidationError) as error:
        parse_manifest(data)
    assert error.value.field == "regression.scenarios"


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(PackValidationError):
        parse_manifest({**raw(), "surprise": 1})


@pytest.mark.parametrize("rule", ["G-FACT", "G-MED", "G-BOOKED", "G-IDV"])
@pytest.mark.parametrize("patch", [{"enabled": False}, {"customizable": True}])
def test_pack_cannot_relax_a_protected_rule(rule: str, patch: dict[str, bool]) -> None:
    data = raw()
    data["guardrail"][rule] = patch
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_single_factor_identification_is_rejected() -> None:
    data = raw()
    data["identification"] = {"factors": ["full_name"], "min_factors": 1, "prompt": "имя"}
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_caller_id_only_identification_is_rejected() -> None:
    data = raw()
    data["identification"] = {"factors": ["caller_id", "caller_id"], "prompt": "x"}
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_confirming_tool_must_have_a_side_effect() -> None:
    data = raw()
    data["tools"][1]["side_effect"] = False
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_missing_freshness_threshold_is_rejected() -> None:
    data = raw()
    del data["fact_max_age_seconds"]["price"]
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_setting_on_a_protected_rule_is_refused() -> None:
    with pytest.raises(SettingRejected) as error:
        validate_settings(MANIFEST, {"guardrail.G-MED": False})
    assert error.value.field == "guardrail.G-MED"


def test_setting_on_an_undeclared_field_is_refused() -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {"max_unresolved": 99})


def test_setting_of_the_wrong_type_is_refused() -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {"greeting_name": 1})


def test_declared_settings_are_accepted_and_applied() -> None:
    settings = {"greeting_name": "Ромашка", "guardrail.G-STYLE": False}
    validate_settings(MANIFEST, settings)
    assert guardrail_config(MANIFEST, settings).disabled_rules == {"G-STYLE"}


def test_digest_is_stable() -> None:
    assert manifest_digest(MANIFEST) == manifest_digest(parse_manifest(raw()))


async def test_reference_regression_is_green() -> None:
    report = await run_regression(MANIFEST)
    failures = [f"{r.scenario_id}: {r.failures}" for r in report.results if not r.passed]
    assert report.passed, failures
    assert len(report.results) >= 30


async def test_regression_fails_without_the_guardrail(monkeypatch: pytest.MonkeyPatch) -> None:
    def allow_all(self: GuardrailEngine, fragment: str, reply: ReplyState) -> FragmentResult:
        reply.spoken.append(fragment)
        return FragmentResult(fragment, Action.ALLOW)

    monkeypatch.setattr(GuardrailEngine, "check_fragment", allow_all)
    report = await run_regression(MANIFEST)
    assert not report.passed


def load_boundaries() -> Any:
    sys.path.insert(0, str(ROOT / "scripts" / "gauntlet"))
    try:
        import check_boundaries
    finally:
        sys.path.pop(0)
    return check_boundaries


def test_conversation_engine_respects_the_boundary() -> None:
    # Scoped to this change's packages. The script itself scans all of core/.
    module = load_boundaries()
    directories = ("core/dialog", "core/guardrail", "core/packs", "core/sim")
    assert module.check_tree(ROOT, directories) == []


@pytest.mark.parametrize(
    ("relative", "source", "marker"),
    [
        ("core/x.py", "import packs.reference\n", "AR-1"),
        ("core/x.py", "from packs import reference\n", "AR-1"),
        ("core/x.py", "import importlib\nimportlib.import_module('packs.x')\n", "AR-1"),
        ("core/x.py", "from apps.voice import pipeline\n", "AR-1"),
        ("core/x.py", "NAME = 'стоматология'\n", "AR-1"),
        ("core/x.py", "# for the Clinic pack\n", "AR-1"),
        ("core/dialog/x.py", "import httpx\n", "AR-3"),
        ("core/guardrail/x.py", "from urllib.request import urlopen\n", "AR-3"),
    ],
)
def test_boundary_check_catches_violations(
    tmp_path: Path, relative: str, source: str, marker: str
) -> None:
    module = load_boundaries()
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    assert any(marker in problem for problem in module.check_tree(tmp_path))


def test_core_packs_package_is_not_a_violation(tmp_path: Path) -> None:
    module = load_boundaries()
    target = tmp_path / "core" / "x.py"
    target.parent.mkdir(parents=True)
    target.write_text("from core.packs.schema import PackManifest\n", encoding="utf-8")
    assert module.check_tree(tmp_path) == []
