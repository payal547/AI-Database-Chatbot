"""Shared pytest fixtures ensuring test isolation from real credentials and local logs."""

from pathlib import Path

import pytest

from app.core.config import clear_settings_cache
from app.core.logging import reset_request_id, set_request_id, shutdown_logging


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Ensure tests never use real .env API keys or write logs into the repo logs/ folder."""
    monkeypatch.delenv("APP_HOST", raising=False)
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("DATABASE_TYPE", raising=False)
    monkeypatch.delenv("DATABASE_URI", raising=False)
    monkeypatch.delenv("DATABASE_NAME", raising=False)
    monkeypatch.delenv("DATABASE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    clear_settings_cache()
    token = set_request_id("-")
    try:
        yield
    finally:
        shutdown_logging()
        reset_request_id(token)
        clear_settings_cache()
