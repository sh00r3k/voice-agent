from __future__ import annotations

from uuid import uuid4

import pytest

from apps.console.access import OutOfScope, Permission, Principal
from apps.console.auth import Identity, hash_password, issue_token, read_token, verify_password
from apps.console.config import ConfigError, ConsoleConfig

SECRET = "s" * 40


def test_password_round_trip() -> None:
    stored = hash_password("synthetic-pass")
    assert verify_password("synthetic-pass", stored)
    assert not verify_password("other", stored)


@pytest.mark.parametrize("stored", ["", "scrypt$1", "md5$1$1$1$00$00", "scrypt$x$8$1$zz$zz"])
def test_malformed_hash_never_verifies(stored: str) -> None:
    assert not verify_password("x", stored)


def test_token_round_trip() -> None:
    who = Identity(uuid4(), uuid4())
    assert read_token(issue_token(who, SECRET, 60), SECRET) == who


def test_expired_token_is_refused() -> None:
    assert read_token(issue_token(Identity(uuid4(), uuid4()), SECRET, -1), SECRET) is None


def test_token_signed_with_other_secret_is_refused() -> None:
    token = issue_token(Identity(uuid4(), uuid4()), "o" * 40, 60)
    assert read_token(token, SECRET) is None


def test_payload_cannot_be_swapped_under_a_signature() -> None:
    first = issue_token(Identity(uuid4(), uuid4()), SECRET, 60)
    second = issue_token(Identity(uuid4(), uuid4()), SECRET, 60)
    forged = second.split(".")[0] + "." + first.split(".")[1]
    assert read_token(forged, SECRET) is None


@pytest.mark.parametrize("junk", ["", ".", "abc", "é.é", "a.b.c"])
def test_junk_token_is_refused(junk: str) -> None:
    assert read_token(junk, SECRET) is None


def test_short_secret_is_refused() -> None:
    with pytest.raises(ConfigError):
        ConsoleConfig(database_url="postgresql://x", session_secret="short")


def _principal(role: str, locations: frozenset | None) -> Principal:
    return Principal(uuid4(), uuid4(), role, locations)


def test_role_matrix() -> None:
    operator = _principal("operator", frozenset())
    manager = _principal("manager", None)
    owner = _principal("owner", None)
    assert operator.can(Permission.CALLS) and not operator.can(Permission.USAGE)
    assert not operator.can(Permission.SETTINGS)
    assert manager.can(Permission.USAGE) and not manager.can(Permission.USAGE_EXPORT)
    assert owner.can(Permission.USAGE_EXPORT)


def test_unknown_role_has_no_permissions() -> None:
    assert not _principal("auditor", None).can(Permission.CALLS)


def test_narrow_refuses_foreign_branch() -> None:
    mine, other = uuid4(), uuid4()
    principal = _principal("operator", frozenset({mine}))
    assert principal.narrow(mine) == [mine]
    assert principal.narrow(None) == frozenset({mine})
    with pytest.raises(OutOfScope):
        principal.narrow(other)
