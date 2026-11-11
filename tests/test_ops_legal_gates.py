from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from core.ops.legal_gates import (
    Action,
    ActionBlocked,
    LegalGatesUnavailable,
    load_registry,
    require_audio_recording_allowed,
    require_tenant_activation_allowed,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "config" / "legal-gates.yaml"


@pytest.mark.parametrize("pack", ["clinic", "dental"])
def test_activation_with_open_lg1_is_refused(pack: str) -> None:
    with pytest.raises(ActionBlocked) as error:
        require_tenant_activation_allowed(pack, REGISTRY)
    assert "LG-1" in error.value.gate_ids


@pytest.mark.parametrize("pack", ["clinic", "dental"])
def test_audio_recording_with_open_lg2_is_refused(pack: str) -> None:
    with pytest.raises(ActionBlocked) as error:
        require_audio_recording_allowed(pack, REGISTRY)
    assert error.value.gate_ids == ("LG-2",)


def close(tmp_path: Path, *ids: str) -> Path:
    data = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    for gate in data["gates"]:
        if gate["id"] in ids:
            gate.update(
                status="closed", closed_on="2027-01-10", lawyer="Синтетический Ю.", conclusion="ok"
            )
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_closing_lg1_and_lg7_allows_activation(tmp_path: Path) -> None:
    path = close(tmp_path, "LG-1", "LG-7")
    require_tenant_activation_allowed("clinic", path)
    with pytest.raises(ActionBlocked):
        require_audio_recording_allowed("clinic", path)


def test_open_lg7_blocks_every_pack(tmp_path: Path) -> None:
    path = close(tmp_path, "LG-1")
    with pytest.raises(ActionBlocked) as error:
        require_tenant_activation_allowed("clinic", path)
    assert error.value.gate_ids == ("LG-7",)


def test_closing_without_lawyer_is_invalid(tmp_path: Path) -> None:
    data = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    data["gates"][0].update(status="closed", closed_on="2027-01-10")
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(LegalGatesUnavailable):
        load_registry(path)


def test_missing_registry_refuses(tmp_path: Path) -> None:
    with pytest.raises(LegalGatesUnavailable):
        require_tenant_activation_allowed("any", tmp_path / "missing.yaml")


def test_open_outbound_gate_blocks_any_pack() -> None:
    assert load_registry(REGISTRY).open_gates(Action.OUTBOUND_LAUNCH, "x") == ("LG-3", "LG-4")
