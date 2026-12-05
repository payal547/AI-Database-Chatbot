"""Tests for structured logging, rotating files, request ID propagation, and secret masking."""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.logging import (
    configure_logging,
    get_logger,
    reset_request_id,
    set_request_id,
    shutdown_logging,
)
from app.core.security import InMemoryRateLimiter, is_valid_request_id, mask_secrets


def test_logging_creates_directory_app_log_and_error_log(tmp_path: Path) -> None:
    log_dir = tmp_path / "custom_logs"
    settings = Settings(log_dir=log_dir, log_level="INFO")
    configure_logging(settings, include_console=False)

    logger = get_logger("test.module")
    token = set_request_id("req-abc12345")
    try:
        logger.info("Startup event", extra={"event_name": "app_start", "event_details": {"port": 8000}})
        try:
            raise RuntimeError("boom detail")
        except RuntimeError:
            logger.exception("Unhandled failure", extra={"event_name": "error_event"})
    finally:
        reset_request_id(token)
        shutdown_logging()

    app_log = log_dir / "app.log"
    error_log = log_dir / "error.log"
    assert log_dir.is_dir()
    assert app_log.is_file()
    assert error_log.is_file()

    app_lines = [json.loads(line) for line in app_log.read_text(encoding="utf-8").splitlines()]
    error_lines = [json.loads(line) for line in error_log.read_text(encoding="utf-8").splitlines()]

    assert len(app_lines) == 2
    assert app_lines[0]["level"] == "INFO"
    assert app_lines[0]["request_id"] == "req-abc12345"
    assert app_lines[0]["event"] == "app_start"
    assert app_lines[0]["details"] == {"port": 8000}

    assert len(error_lines) == 1
    assert error_lines[0]["level"] == "ERROR"
    assert error_lines[0]["request_id"] == "req-abc12345"
    assert "RuntimeError: boom detail" in error_lines[0]["exception"]


def test_log_rotation_creates_backup_files(tmp_path: Path) -> None:
    log_dir = tmp_path / "rotating_logs"
    settings = Settings(
        log_dir=log_dir,
        log_level="INFO",
        log_max_bytes=1024,
        log_backup_count=2,
    )
    configure_logging(settings, include_console=False)
    logger = get_logger("test.rotation")

    try:
        for i in range(40):
            logger.info(f"Log line {i} payload=" + ("x" * 100))
    finally:
        shutdown_logging()

    assert (log_dir / "app.log").exists()
    assert (log_dir / "app.log.1").exists()


def test_secret_masking_in_helper_and_logs(tmp_path: Path) -> None:
    fake_gemini = "AIzaSySecretKey1234567890abcdef"
    fake_aq_token = "AQ.FakeTokenValue1234567890abcdef"
    fake_db_uri = "postgresql://admin:MySecretPass99@localhost:5432/prod"

    sample = (
        f"key={fake_gemini} token={fake_aq_token} "
        f"Authorization: Bearer SecretBearer987654321 db={fake_db_uri}"
    )
    masked = mask_secrets(sample, extra_secrets=[fake_gemini])
    assert fake_gemini not in masked
    assert fake_aq_token not in masked
    assert "SecretBearer987654321" not in masked
    assert "MySecretPass99" not in masked

    log_dir = tmp_path / "masked_logs"
    settings = Settings(
        log_dir=log_dir,
        gemini_api_key=fake_gemini,  # type: ignore[arg-type]
    )
    configure_logging(settings, include_console=False)
    logger = get_logger("test.secrets")
    try:
        logger.info("Connecting with %s and %s", fake_gemini, fake_db_uri)
        logger.error("Failure with token %s", fake_aq_token, extra={"event_details": {"raw": fake_gemini}})
    finally:
        shutdown_logging()

    app_text = (log_dir / "app.log").read_text(encoding="utf-8")
    error_text = (log_dir / "error.log").read_text(encoding="utf-8")
    for text in (app_text, error_text):
        assert fake_aq_token not in text
        assert "***REDACTED" in text
    assert fake_gemini not in app_text
    assert "MySecretPass99" not in app_text


def test_request_id_validation_and_rate_limiter() -> None:
    assert is_valid_request_id("req-12345678") is True
    assert is_valid_request_id("bad\nheader") is False
    assert is_valid_request_id("short") is False

    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.allow_request("127.0.0.1") is True
    assert limiter.allow_request("127.0.0.1") is True
    assert limiter.allow_request("127.0.0.1") is False
