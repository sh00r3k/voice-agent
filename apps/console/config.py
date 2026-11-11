"""Console settings, taken from the environment only (SR-6)."""

from __future__ import annotations

import os
from dataclasses import dataclass

_MIN_SECRET = 32


class ConfigError(RuntimeError):
    """A required setting is missing or too weak."""


@dataclass(frozen=True)
class ConsoleConfig:
    database_url: str
    session_secret: str
    session_ttl_seconds: int = 8 * 3600
    cookie_secure: bool = True

    def __post_init__(self) -> None:
        if len(self.session_secret) < _MIN_SECRET:
            raise ConfigError("session secret too short")

    @classmethod
    def from_env(cls) -> ConsoleConfig:
        """Read settings; the database URL must log in as the ``app_api`` role."""
        try:
            return cls(
                database_url=os.environ["CONSOLE_DATABASE_URL"],
                session_secret=os.environ["CONSOLE_SESSION_SECRET"],
            )
        except KeyError as missing:
            raise ConfigError(f"missing setting: {missing.args[0]}") from None
