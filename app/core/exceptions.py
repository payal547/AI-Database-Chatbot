"""Centralized domain exception hierarchy for the AI Database Chatbot."""

from typing import Any


class AppError(Exception):
    """Base exception for all application-level errors."""

    status_code: int = 500
    error_code: str = "app_error"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class ValidationError(AppError):
    """Raised when user input or query parameters fail validation."""

    status_code = 400
    error_code = "validation_error"


class SecurityViolationError(AppError):
    """Raised when input violates security or prompt-hygiene rules."""

    status_code = 400
    error_code = "security_violation"


class RateLimitExceededError(AppError):
    """Raised when a caller exceeds the configured request rate limit."""

    status_code = 429
    error_code = "rate_limit_exceeded"


class ConfigurationError(AppError):
    """Raised when required application configuration is invalid or missing."""

    status_code = 503
    error_code = "configuration_error"


class DatabaseUnavailableError(AppError):
    """Raised when no database is connected or the backing store is unreachable."""

    status_code = 503
    error_code = "database_unavailable"


class RetrievalError(AppError):
    """Raised when data retrieval fails during execution."""

    status_code = 502
    error_code = "retrieval_error"


class LLMError(AppError):
    """Base exception for LLM provider integration errors."""

    status_code = 502
    error_code = "llm_error"


class LLMConfigurationError(LLMError):
    """Raised when an LLM provider is missing required credentials or config."""

    status_code = 503
    error_code = "llm_not_configured"


class LLMTimeoutError(LLMError):
    """Raised when an upstream LLM API request times out."""

    status_code = 504
    error_code = "llm_timeout"


class LLMRateLimitError(LLMError):
    """Raised when an upstream LLM provider throttles requests."""

    status_code = 429
    error_code = "llm_rate_limited"


class LLMResponseError(LLMError):
    """Raised when an LLM provider returns an empty, blocked, or invalid response."""

    status_code = 502
    error_code = "llm_invalid_response"


class ResponseValidationError(AppError):
    """Raised when post-generation validation detects an unsafe or ungrounded reply."""

    status_code = 502
    error_code = "response_validation_error"


class PipelineNotReadyError(AppError):
    """Raised when the chatbot pipeline cannot run because setup is incomplete."""

    status_code = 503
    error_code = "pipeline_not_ready"

    def __init__(self, message: str, *, readiness: Any) -> None:
        super().__init__(message, details={"readiness": readiness})
        self.readiness = readiness
