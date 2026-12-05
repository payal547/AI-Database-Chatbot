"""Tests for the centralized exception hierarchy."""

from app.core.exceptions import (
    AppError,
    ConfigurationError,
    DatabaseUnavailableError,
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    PipelineNotReadyError,
    RateLimitExceededError,
    ResponseValidationError,
    RetrievalError,
    SecurityViolationError,
    ValidationError,
)


def test_exception_hierarchy_and_status_codes() -> None:
    cases = [
        (ValidationError("bad input"), 400, "validation_error"),
        (SecurityViolationError("blocked"), 400, "security_violation"),
        (RateLimitExceededError("too fast"), 429, "rate_limit_exceeded"),
        (ConfigurationError("missing env"), 503, "configuration_error"),
        (DatabaseUnavailableError("no db"), 503, "database_unavailable"),
        (RetrievalError("query failed"), 502, "retrieval_error"),
        (LLMConfigurationError("no key"), 503, "llm_not_configured"),
        (LLMTimeoutError("timed out"), 504, "llm_timeout"),
        (LLMRateLimitError("429"), 429, "llm_rate_limited"),
        (LLMResponseError("empty"), 502, "llm_invalid_response"),
        (ResponseValidationError("ungrounded"), 502, "response_validation_error"),
        (PipelineNotReadyError("not ready", readiness={"db": False}), 503, "pipeline_not_ready"),
    ]
    for exc, expected_status, expected_code in cases:
        assert isinstance(exc, AppError)
        assert exc.status_code == expected_status
        assert exc.error_code == expected_code

    assert isinstance(LLMTimeoutError("t"), LLMError)
