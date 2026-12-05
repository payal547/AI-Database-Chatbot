"""Unit tests for GeminiProvider using mocked SDK clients (no live API calls)."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
import pytest

from app.core.config import Settings
from app.core.exceptions import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.core.logging import configure_logging, shutdown_logging
from app.llm.base import LLMRequest
from app.llm.gemini_provider import GeminiProvider


class FakeAsyncModels:
    def __init__(self, behaviors: list[Any]) -> None:
        self._behaviors = list(behaviors)
        self.calls = 0

    async def generate_content(self, **_kwargs: Any) -> Any:
        self.calls += 1
        outcome = self._behaviors.pop(0)
        if callable(outcome):
            return await outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def count_tokens(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(total_tokens=42)


def _make_fake_client(behaviors: list[Any]) -> tuple[Any, FakeAsyncModels]:
    models = FakeAsyncModels(behaviors)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return client, models


def _success_response(text: str = "Grounded answer [1]", reason: str = "STOP") -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=reason)],
        usage_metadata=SimpleNamespace(prompt_token_count=15, candidates_token_count=7),
    )


def test_unconfigured_provider_raises_configuration_error() -> None:
    provider = GeminiProvider(api_key=None)
    assert provider.is_configured() is False
    with pytest.raises(LLMConfigurationError):
        asyncio.run(provider.generate(LLMRequest(prompt="hello")))


def test_provider_succeeds_and_returns_normalized_metadata(tmp_path: Path) -> None:
    fake_key = "AIzaSyMockedProviderTestKey123456"
    configure_logging(Settings(log_dir=tmp_path / "logs", gemini_api_key=fake_key), include_console=False)
    fake_client, models = _make_fake_client([_success_response("Row count is 5 [1].")])

    provider = GeminiProvider(
        api_key=fake_key,
        model="gemini-2.5-flash",
        client_factory=lambda _k: fake_client,
    )
    try:
        result = asyncio.run(provider.generate(LLMRequest(prompt="How many rows?")))
        tokens = asyncio.run(provider.count_tokens("How many rows?"))
    finally:
        shutdown_logging()

    assert result.text == "Row count is 5 [1]."
    assert result.provider == "google_gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.finish_reason == "STOP"
    assert result.input_tokens == 15
    assert result.output_tokens == 7
    assert tokens == 42
    assert models.calls == 1

    log_content = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    assert fake_key not in log_content


def test_provider_retries_transient_503_and_recovers() -> None:
    transient_err = genai_errors.ServerError(503, {"error": {"message": "overloaded"}})
    fake_client, models = _make_fake_client([transient_err, _success_response("Recovered [1]")])

    provider = GeminiProvider(
        api_key="AIzaSyRetryTestKey1234567890",
        max_retries=2,
        base_backoff_seconds=0.001,
        client_factory=lambda _k: fake_client,
    )
    result = asyncio.run(provider.generate(LLMRequest(prompt="Retry test")))
    assert result.text == "Recovered [1]"
    assert models.calls == 2


def test_provider_exhausts_retries_on_429_rate_limit() -> None:
    rate_err = genai_errors.ClientError(429, {"error": {"message": "quota exceeded"}})
    fake_client, models = _make_fake_client([rate_err, rate_err])

    provider = GeminiProvider(
        api_key="AIzaSyRateLimitTestKey12345678",
        max_retries=1,
        base_backoff_seconds=0.001,
        client_factory=lambda _k: fake_client,
    )
    with pytest.raises(LLMRateLimitError):
        asyncio.run(provider.generate(LLMRequest(prompt="Quota test")))
    assert models.calls == 2


def test_provider_does_not_retry_auth_failure_401() -> None:
    auth_err = genai_errors.ClientError(401, {"error": {"message": "invalid key AIzaSyLeakAttempt123456"}})
    fake_client, models = _make_fake_client([auth_err])

    provider = GeminiProvider(
        api_key="AIzaSyInvalidAuthKey123456789",
        max_retries=3,
        base_backoff_seconds=0.001,
        client_factory=lambda _k: fake_client,
    )
    with pytest.raises(LLMConfigurationError):
        asyncio.run(provider.generate(LLMRequest(prompt="Auth test")))
    assert models.calls == 1


def test_provider_timeout_raises_llm_timeout_error() -> None:
    async def slow_call() -> Any:
        await asyncio.sleep(0.2)
        return _success_response()

    fake_client, models = _make_fake_client([slow_call, slow_call])
    provider = GeminiProvider(
        api_key="AIzaSyTimeoutTestKey123456789",
        timeout_seconds=0.02,
        max_retries=1,
        base_backoff_seconds=0.001,
        client_factory=lambda _k: fake_client,
    )
    with pytest.raises(LLMTimeoutError):
        asyncio.run(provider.generate(LLMRequest(prompt="Slow query")))
    assert models.calls == 2


def test_provider_rejects_empty_and_safety_blocked_responses() -> None:
    empty_client, _ = _make_fake_client([_success_response(text="   ")])
    provider_empty = GeminiProvider(
        api_key="AIzaSyEmptyTestKey1234567890",
        client_factory=lambda _k: empty_client,
    )
    with pytest.raises(LLMResponseError):
        asyncio.run(provider_empty.generate(LLMRequest(prompt="Empty")))

    blocked_client, _ = _make_fake_client([_success_response(text="...", reason="SAFETY")])
    provider_blocked = GeminiProvider(
        api_key="AIzaSyBlockedTestKey12345678",
        client_factory=lambda _k: blocked_client,
    )
    with pytest.raises(LLMResponseError):
        asyncio.run(provider_blocked.generate(LLMRequest(prompt="Blocked")))
