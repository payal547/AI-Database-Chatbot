"""Tests for centralized configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings, clear_settings_cache, get_settings, load_settings_from_env


def test_default_settings_bind_all_interfaces_and_unconfigured(tmp_path: Path) -> None:
    settings = load_settings_from_env()
    assert settings.app_host == "0.0.0.0"
    assert settings.app_port == 8000
    assert settings.is_gemini_configured is False
    assert settings.is_database_configured is False
    assert settings.get_gemini_api_key() is None
    assert settings.log_dir == tmp_path / "logs"


def test_secret_str_never_exposes_key_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_secret = "AIzaSyFakeTestKeyValue1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    monkeypatch.setenv("DATABASE_URI", "postgresql://user:supersecretpass@localhost:5432/db")

    settings = load_settings_from_env()
    assert settings.is_gemini_configured is True
    assert fake_secret not in repr(settings)
    assert fake_secret not in str(settings)
    assert "supersecretpass" not in repr(settings)
    assert settings.get_gemini_api_key() == fake_secret


@pytest.mark.parametrize("placeholder", ["", "   ", "your_gemini_api_key_here", "changeme"])
def test_placeholder_keys_treated_as_unconfigured(
    monkeypatch: pytest.MonkeyPatch, placeholder: str
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", placeholder)
    settings = load_settings_from_env()
    assert settings.is_gemini_configured is False
    assert settings.get_gemini_api_key() is None


def test_bind_host_validation_accepts_valid_and_rejects_invalid() -> None:
    assert Settings(app_host="0.0.0.0").app_host == "0.0.0.0"
    assert Settings(app_host="127.0.0.1").app_host == "127.0.0.1"
    assert Settings(app_host="localhost").app_host == "localhost"

    with pytest.raises(PydanticValidationError):
        Settings(app_host="   ")

    with pytest.raises(PydanticValidationError):
        Settings(app_host="not-a-valid-host")


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(PydanticValidationError):
        Settings(log_level="VERBOSE")


def test_get_settings_cache_can_be_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_cache()
    first = get_settings()
    assert first.gemini_model == "gemini-2.5-flash"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    assert get_settings().gemini_model == "gemini-2.5-flash"

    clear_settings_cache()
    assert get_settings().gemini_model == "gemini-2.5-pro"
