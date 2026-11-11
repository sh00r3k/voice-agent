"""No service publishes its API schema or docs pages: they map every endpoint for an attacker."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.app import create_api_app
from apps.console.app import create_app
from apps.console.config import ConsoleConfig
from apps.console.fakes import FakePorts
from apps.voice.app import create_voice_app


def _apps() -> list[FastAPI]:
    console = create_app(
        ConsoleConfig("postgresql://unused@127.0.0.1:1/x", "s" * 64), FakePorts()
    )
    return [console, create_api_app(MagicMock()), create_voice_app(MagicMock())]


@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
def test_schema_and_docs_are_not_served(path: str) -> None:
    for app in _apps():
        # No context manager: the lifespan (database pool, heartbeats) does not start.
        response = TestClient(app).get(path)
        assert response.status_code == 404, (app.title, path)
