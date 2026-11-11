from pathlib import Path

import pytest

from callqa.config import MockCRM, load_settings
from callqa.pipeline import Pipeline
from callqa.providers import FakeProvider
from callqa.schemas import CallTranscript, Turn

ROOT = Path(__file__).resolve().parent.parent
CALLS_DIR = ROOT / "data" / "calls"


def load_call(name: str) -> CallTranscript:
    return CallTranscript.model_validate_json((CALLS_DIR / f"{name}.json").read_text())


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def rules(settings):
    return settings.rules["rules"]


@pytest.fixture(scope="session")
def crm():
    return MockCRM()


@pytest.fixture(scope="session")
def all_calls() -> list[CallTranscript]:
    return [
        CallTranscript.model_validate_json(p.read_text()) for p in sorted(CALLS_DIR.glob("*.json"))
    ]


@pytest.fixture()
def fake_pipeline(crm, settings, tmp_path):
    from callqa.providers import DiskCache

    return Pipeline(FakeProvider(), crm=crm, settings=settings, cache=DiskCache(tmp_path))


# Whole Pipecat pipelines and pack regressions run in real time. The turn gate skips them,
# commit, push and CI run them in full.
SLOW_MODULES = frozenset(
    {
        "test_voice_call.py",
        "test_review_data_paths.py",
        "test_voice_wiring.py",
        "test_voice_runtime.py",
        "test_pack_dental.py",
        "test_pack_intake.py",
        "test_voice_pipeline.py",
        "test_core_gaps.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.name in SLOW_MODULES:
            item.add_marker(pytest.mark.slow)


def turns(*pairs: tuple[str, str]) -> list[Turn]:
    return [
        Turn(index=i, speaker=s, start=float(i), end=float(i) + 0.5, text=t)
        for i, (s, t) in enumerate(pairs)
    ]


@pytest.fixture(scope="session")
def cleared_gates(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real legal-gates registry with every blocker closed by a synthetic lawyer.

    For tests of what happens after activation; the blocking itself is tested on the real file.
    """
    import yaml

    data = yaml.safe_load((ROOT / "config" / "legal-gates.yaml").read_text("utf-8"))
    for gate in data["gates"]:
        gate.update(
            status="closed", closed_on="2027-01-10", lawyer="Синтетический Ю.", conclusion="ok"
        )
    path = tmp_path_factory.mktemp("legal") / "legal-gates.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path
