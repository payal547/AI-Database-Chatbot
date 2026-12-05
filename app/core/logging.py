"""Structured logging with rotating file handlers, request IDs, and secret masking."""

from collections.abc import Sequence
from contextvars import ContextVar, Token
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from typing import Any

from app.core.config import Settings
from app.core.security import mask_secrets

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_APP_LOGGER_NAME = "app"


def get_request_id() -> str:
    """Return the active request correlation ID or '-' outside a request."""
    return request_id_ctx.get()


def set_request_id(request_id: str) -> Token[str]:
    """Bind a request correlation ID to the current async execution context."""
    return request_id_ctx.set(request_id)


def reset_request_id(token: Token[str]) -> None:
    """Restore the previous request correlation ID context."""
    request_id_ctx.reset(token)


class RequestIdFilter(logging.Filter):
    """Inject the current contextvars request_id onto every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None) or getattr(record, "request_id") == "-":
            record.request_id = get_request_id()
        return True


class SecretMaskingFilter(logging.Filter):
    """Scrub secret values and credential patterns before any log record is emitted."""

    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def _scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            return mask_secrets(value, self._extra_secrets)
        if isinstance(value, dict):
            return {k: self._scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._scrub(item) for item in value]
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            if record.args:
                try:
                    formatted = record.msg % record.args
                    record.msg = mask_secrets(formatted, self._extra_secrets)
                    record.args = None
                except (TypeError, ValueError):
                    record.msg = mask_secrets(record.msg, self._extra_secrets)
                    record.args = tuple(self._scrub(arg) for arg in record.args) if isinstance(record.args, tuple) else self._scrub(record.args)
            else:
                record.msg = mask_secrets(record.msg, self._extra_secrets)

        if hasattr(record, "event_details"):
            record.event_details = self._scrub(record.event_details)

        if record.exc_text:
            record.exc_text = mask_secrets(record.exc_text, self._extra_secrets)

        return True


class StructuredJsonFormatter(logging.Formatter):
    """Render structured JSON log lines with timestamp, level, module, request_id, and event."""

    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "request_id": getattr(record, "request_id", get_request_id()),
            "event": getattr(record, "event_name", record.funcName),
            "message": mask_secrets(record.getMessage(), self._extra_secrets),
        }

        event_details = getattr(record, "event_details", None)
        if isinstance(event_details, dict) and event_details:
            payload["details"] = event_details

        if record.exc_info:
            raw_tb = self.formatException(record.exc_info)
            payload["exception"] = mask_secrets(raw_tb, self._extra_secrets)
        elif record.exc_text:
            payload["exception"] = mask_secrets(record.exc_text, self._extra_secrets)

        return json.dumps(payload, default=str, ensure_ascii=False)


def shutdown_logging() -> None:
    """Flush and close all handlers attached to the application logger."""
    logger = logging.getLogger(_APP_LOGGER_NAME)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def configure_logging(
    settings: Settings,
    *,
    extra_secrets: Sequence[str] = (),
    include_console: bool = True,
) -> Path:
    """Initialize logs/, rotating app.log & error.log handlers, and secret masking."""
    log_dir = settings.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    shutdown_logging()

    combined_secrets = tuple(dict.fromkeys([*settings.get_secret_values(), *extra_secrets]))
    formatter = StructuredJsonFormatter(extra_secrets=combined_secrets)
    request_filter = RequestIdFilter()
    secret_filter = SecretMaskingFilter(extra_secrets=combined_secrets)

    app_logger = logging.getLogger(_APP_LOGGER_NAME)
    app_logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
    app_logger.propagate = True

    app_log_handler = RotatingFileHandler(
        filename=log_dir / "app.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    app_log_handler.setLevel(getattr(logging, settings.log_level, logging.INFO))
    app_log_handler.setFormatter(formatter)
    app_log_handler.addFilter(request_filter)
    app_log_handler.addFilter(secret_filter)
    app_logger.addHandler(app_log_handler)

    error_log_handler = RotatingFileHandler(
        filename=log_dir / "error.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    error_log_handler.setLevel(logging.ERROR)
    error_log_handler.setFormatter(formatter)
    error_log_handler.addFilter(request_filter)
    error_log_handler.addFilter(secret_filter)
    app_logger.addHandler(error_log_handler)

    if include_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, settings.log_level, logging.INFO))
        console_handler.setFormatter(formatter)
        console_handler.addFilter(request_filter)
        console_handler.addFilter(secret_filter)
        app_logger.addHandler(console_handler)

    return log_dir


def get_logger(name: str) -> logging.Logger:
    """Return a child logger within the configured 'app' namespace."""
    normalized = name if name.startswith(f"{_APP_LOGGER_NAME}.") or name == _APP_LOGGER_NAME else f"{_APP_LOGGER_NAME}.{name}"
    return logging.getLogger(normalized)
