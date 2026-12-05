"""Centralized configuration management loaded from environment variables."""

from functools import lru_cache
import ipaddress
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

_PLACEHOLDER_KEY_VALUES = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "changeme",
}

_ALLOWED_HOST_NAMES = {"localhost"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _normalize_optional_secret(raw_value: str | None) -> SecretStr | None:
    """Convert non-empty non-placeholder env values into a Pydantic SecretStr."""
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if cleaned.lower() in _PLACEHOLDER_KEY_VALUES:
        return None
    return SecretStr(cleaned)


def _parse_origins(raw_origins: str | None) -> tuple[str, ...]:
    """Parse comma-separated CORS origins with localhost-only defaults."""
    if not raw_origins or not raw_origins.strip():
        return ("http://127.0.0.1:8000", "http://localhost:8000")
    origins = tuple(item.strip() for item in raw_origins.split(",") if item.strip())
    return origins or ("http://127.0.0.1:8000", "http://localhost:8000")


class Settings(BaseModel):
    """Validated, secret-safe runtime settings for the backend service."""

    app_name: str = Field(default="AI Database Chatbot", min_length=1, max_length=100)
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)

    log_level: str = "INFO"
    log_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "logs")
    log_max_bytes: int = Field(default=5_242_880, ge=1024)
    log_backup_count: int = Field(default=5, ge=1, le=50)

    max_query_length: int = Field(default=2000, ge=1, le=10000)
    max_context_chars: int = Field(default=12000, ge=500, le=100000)
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)
    cors_allowed_origins: tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    )

    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    gemini_timeout_seconds: float = Field(default=20.0, gt=0.0, le=300.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)
    gemini_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    database_type: str | None = None
    database_uri: SecretStr | None = None
    database_name: str | None = None
    database_timeout_seconds: float = Field(default=3.0, gt=0.0, le=60.0)

    @field_validator("app_host")
    @classmethod
    def validate_bind_host(cls, value: str) -> str:
        """Validate that APP_HOST is a valid bind IP (e.g. 0.0.0.0 or 127.0.0.1) or localhost."""
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("APP_HOST must not be empty.")
        if cleaned in _ALLOWED_HOST_NAMES:
            return cleaned
        try:
            ipaddress.ip_address(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"APP_HOST must be a valid IP address (such as '0.0.0.0' or '127.0.0.1') or 'localhost', got '{value}'."
            ) from exc
        return cleaned

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Ensure log level is a valid standard Python logging level."""
        upper = value.strip().upper()
        if upper not in _VALID_LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got '{value}'.")
        return upper

    @property
    def is_gemini_configured(self) -> bool:
        """Return True only when a non-empty Gemini API key is configured."""
        return self.gemini_api_key is not None and bool(self.gemini_api_key.get_secret_value())

    @property
    def is_database_configured(self) -> bool:
        """Return True only when database configuration has been explicitly supplied."""
        return bool(self.database_type or self.database_uri)

    def get_gemini_api_key(self) -> str | None:
        """Return the raw Gemini API key exclusively for internal SDK initialization."""
        if self.gemini_api_key is None:
            return None
        return self.gemini_api_key.get_secret_value()

    def get_database_uri(self) -> str | None:
        """Return the raw database URI exclusively for internal connector initialization."""
        if self.database_uri is None:
            return None
        return self.database_uri.get_secret_value()

    def get_secret_values(self) -> list[str]:
        """Return active secret strings so logging filters can redact them dynamically."""
        secrets: list[str] = []
        if self.gemini_api_key is not None:
            secrets.append(self.gemini_api_key.get_secret_value())
        if self.database_uri is not None:
            secrets.append(self.database_uri.get_secret_value())
        return secrets


def load_settings_from_env() -> Settings:
    """Build a Settings instance from the current process environment."""
    raw_log_dir = os.getenv("LOG_DIR", "logs").strip() or "logs"
    log_dir_path = Path(raw_log_dir)
    if not log_dir_path.is_absolute():
        log_dir_path = PROJECT_ROOT / log_dir_path

    raw_db_type = os.getenv("DATABASE_TYPE", "").strip().lower() or None
    raw_db_name = os.getenv("DATABASE_NAME", "").strip() or None
    return Settings(
        app_name=os.getenv("APP_NAME", "AI Database Chatbot").strip() or "AI Database Chatbot",
        app_env=(os.getenv("APP_ENV", "development").strip().lower() or "development"),  # type: ignore[arg-type]
        app_host=os.getenv("APP_HOST", "0.0.0.0"),
        app_port=int((os.getenv("APP_PORT", "8000").strip() or "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        log_dir=log_dir_path,
        log_max_bytes=int((os.getenv("LOG_MAX_BYTES", "5242880").strip() or "5242880")),
        log_backup_count=int((os.getenv("LOG_BACKUP_COUNT", "5").strip() or "5")),
        max_query_length=int((os.getenv("MAX_QUERY_LENGTH", "2000").strip() or "2000")),
        max_context_chars=int((os.getenv("MAX_CONTEXT_CHARS", "12000").strip() or "12000")),
        rate_limit_per_minute=int((os.getenv("RATE_LIMIT_PER_MINUTE", "60").strip() or "60")),
        cors_allowed_origins=_parse_origins(os.getenv("CORS_ALLOWED_ORIGINS")),
        gemini_api_key=_normalize_optional_secret(os.getenv("GEMINI_API_KEY")),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        gemini_timeout_seconds=float(
            (os.getenv("GEMINI_TIMEOUT_SECONDS", "20.0").strip() or "20.0")
        ),
        gemini_max_retries=int((os.getenv("GEMINI_MAX_RETRIES", "2").strip() or "2")),
        gemini_temperature=float((os.getenv("GEMINI_TEMPERATURE", "0.1").strip() or "0.1")),
        database_type=raw_db_type,
        database_uri=_normalize_optional_secret(os.getenv("DATABASE_URI")),
        database_name=raw_db_name,
        database_timeout_seconds=float(
            (os.getenv("DATABASE_TIMEOUT_SECONDS", "3.0").strip() or "3.0")
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache validated application settings."""
    return load_settings_from_env()


def clear_settings_cache() -> None:
    """Reset cached settings (primarily for isolated tests)."""
    get_settings.cache_clear()
