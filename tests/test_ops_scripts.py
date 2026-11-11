"""Shell scripts of deploy/ and scripts/ops/ run with stub commands. Synthetic data only."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "scripts" / "ops"


def stub(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def deploy(tmp_path: Path, smoke_exit: str, previous: str | None) -> tuple[int, list[str]]:
    calls = tmp_path / "calls.log"
    state = tmp_path / "state"
    state.mkdir()
    if previous:
        (state / "current-image").write_text(previous + "\n")
    env = {
        **os.environ,
        "CI_GREEN": "1",
        "DEPLOY_STATE_DIR": str(state),
        "COMPOSE": str(stub(tmp_path / "compose", f'echo "compose $IMAGE $*" >>{calls}\n')),
        "VOICE_ROLLOUT": str(
            stub(tmp_path / "voice", f'echo "voice $VOICE_AGENT_IMAGE $1" >>{calls}\n')
        ),
        # Fails for the new image only, so the rollback smoke is green.
        "SMOKE": str(
            stub(tmp_path / "smoke", f'[[ "$IMAGE" == new ]] && exit {smoke_exit}; exit 0\n')
        ),
    }
    result = subprocess.run([OPS / "deploy.sh", "new"], env=env, capture_output=True, text=True)
    return result.returncode, calls.read_text().splitlines()


def test_green_smoke_records_image(tmp_path: Path) -> None:
    code, calls = deploy(tmp_path, "0", "old")
    assert code == 0
    assert (tmp_path / "state" / "current-image").read_text().strip() == "new"
    assert "voice new blue" in calls and not any("old" in c for c in calls)
    assert (tmp_path / "state" / "current-colour").read_text().strip() == "blue"


def test_red_smoke_rolls_back_to_previous_image(tmp_path: Path) -> None:
    code, calls = deploy(tmp_path, "1", "old")
    assert code == 1
    assert (tmp_path / "state" / "current-image").read_text().strip() == "old"
    assert calls[-1] == "voice old green"
    assert any(c.startswith("compose old up -d") for c in calls)


def test_deploy_without_green_ci_is_refused(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "CI_GREEN"}
    result = subprocess.run([OPS / "deploy.sh", "new"], env=env, capture_output=True, text=True)
    assert result.returncode == 3


def test_ssh_audit_writes_clean_json_line(tmp_path: Path) -> None:
    log = tmp_path / "ssh.log"
    env = {
        "PATH": os.environ["PATH"],
        "SSH_AUDIT_LOG": str(log),
        "PAM_TYPE": "open_session",
        "PAM_USER": "ops",
        "PAM_RHOST": '203.0.113.7","x":"y',
        "PAM_TTY": "ssh",
        "PAM_SERVICE": "sshd",
    }
    subprocess.run([OPS / "ssh-audit.sh"], env=env, check=True)
    entry = json.loads(log.read_text())
    assert entry["event"] == "open_session" and entry["user"] == "ops"
    assert entry["rhost"] == "203.0.113.7x:y"
    assert set(entry) == {"ts", "event", "user", "rhost", "tty", "service"}


def test_compose_files_reference_voice_and_secrets_only_from_env() -> None:
    compose = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())
    voice = yaml.safe_load((ROOT / "deploy" / "voice" / "compose.yaml").read_text())
    # The voice project is separate: a shared service name would fight over containers.
    assert not set(compose["services"]) & set(voice["services"])
    text = (ROOT / "deploy" / "compose.yaml").read_text()
    assert "PASSWORD: ${" in text and "change-me" not in text
    for port in [s.get("ports", []) for s in compose["services"].values()]:
        assert all(p.startswith("127.0.0.1:") for p in port)


def podman_works() -> bool:
    if shutil.which("podman") is None:
        return False
    return subprocess.run(["podman", "info"], capture_output=True).returncode == 0


@pytest.mark.slow  # Starts a container: not for the turn gate.
@pytest.mark.skipif(not podman_works(), reason="podman is not usable here")
def test_alert_rules_pass_promtool() -> None:
    monitoring = ROOT / "deploy" / "monitoring"
    result = subprocess.run(
        ["podman", "run", "--rm", "--entrypoint", "promtool", "-v", f"{monitoring}:/m:ro,Z",
         "docker.io/prom/prometheus:v3.5.0", "test", "rules", "/m/tests/alerts_test.yml"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_compose_wrapper_ignores_cdpath(tmp_path: Path) -> None:
    # With CDPATH exported, a bare `cd` prints the path and `$(cd … && pwd)` returns it twice.
    env_file = tmp_path / "env"
    env_file.write_text("APP_ENV=stage\n")
    env = {
        **os.environ,
        "CDPATH": f".:{tmp_path}",
        "DEPLOY_ENV_FILE": str(env_file),
        "COMPOSE_BIN": str(stub(tmp_path / "compose", 'printf "%s\\n" "$@"\n')),
    }
    result = subprocess.run(
        # A relative path, as typed by hand: `cd` consults CDPATH only for those.
        ["scripts/ops/compose.sh", "config"], env=env, capture_output=True, text=True,
        check=True, cwd=ROOT,
    )
    args = result.stdout.splitlines()
    assert args[args.index("--project-directory") + 1] == str(ROOT / "deploy")
    assert str(ROOT / "deploy" / "compose.stage.yaml") in args


def test_voice_project_reaches_postgres_over_the_shared_network() -> None:
    compose = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())
    voice = yaml.safe_load((ROOT / "deploy" / "voice" / "compose.yaml").read_text())
    ops_net = compose["networks"]["core"]
    voice_net = voice["networks"]["core"]
    # Two compose projects get two default networks: without this one `postgres` does not resolve.
    assert ops_net["name"] == voice_net["name"]
    assert voice_net.get("external") is True and not ops_net.get("external")
    for name in ("postgres", "prometheus"):
        assert "core" in compose["services"][name]["networks"], name
    for name in ("api", "voice-blue", "voice-green", "voice-reaper"):
        assert "core" in voice["services"][name]["networks"], name
    # Redis stays private to the voice project.
    assert "networks" not in voice["services"]["redis"]


def test_voice_rollout_uses_the_configured_compose(tmp_path: Path) -> None:
    calls = tmp_path / "calls.log"
    compose = stub(
        tmp_path / "compose", f'echo "$*" >>{calls}\n[ "$1" = ps ] && echo healthy\nexit 0\n'
    )
    env = {**os.environ, "COMPOSE_BIN": str(compose)}
    subprocess.run([ROOT / "deploy" / "voice" / "rollout.sh", "blue"], env=env, check=True)
    assert calls.read_text().splitlines() == [
        "up -d --no-deps voice-blue",
        "ps --format {{.Health}} voice-blue",
        "stop voice-green",
    ]


def test_activate_tenant_runs_the_admin_tool_with_its_arguments(tmp_path: Path) -> None:
    calls = tmp_path / "calls.log"
    env = {**os.environ, "COMPOSE": str(stub(tmp_path / "compose", f'echo "$*" >>{calls}\n'))}
    args = ["activate", "--tenant", "00000000-0000-0000-0000-000000000001", "--pack", "p"]
    subprocess.run([OPS / "activate-tenant.sh", *args], env=env, check=True)
    assert calls.read_text().splitlines() == [
        "--profile tools run --rm admin python -m apps.admin.activate " + " ".join(args)
    ]
    assert subprocess.run([OPS / "activate-tenant.sh"], env=env).returncode == 2
