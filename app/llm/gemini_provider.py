"""Google Gemini implementation of the provider-independent LLMProvider interface."""

import asyncio
from collections.abc import Callable
import random
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import SecretStr

from app.core.exceptions import (
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.core.logging import get_logger
from app.core.security import mask_secrets
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

logger = get_logger("llm.gemini")

_BLOCKED_FINISH_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


class GeminiProvider(LLMProvider):
    """Resilient Google Gemini adapter with timeouts, bounded retries, and safe logging."""

    def __init__(
        self,
        api_key: str | SecretStr | None,
        *,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        base_backoff_seconds: float = 0.4,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        raw_key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        cleaned_key = raw_key.strip() if isinstance(raw_key, str) else None
        self._api_key: str | None = cleaned_key or None
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._default_temperature = default_temperature
        self._base_backoff_seconds = base_backoff_seconds
        self._client_factory = client_factory or (lambda key: genai.Client(api_key=key))
        self._client: Any | None = None

    @property
    def provider_name(self) -> str:
        return "google_gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> Any:
        if not self._api_key:
            logger.warning(
                "Gemini provider is not configured (missing API key).",
                extra={"event_name": "gemini_unconfigured"},
            )
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in your local .env file."
            )
        if self._client is None:
            self._client = self._client_factory(self._api_key)
            logger.info(
                "Initialized Gemini SDK client.",
                extra={
                    "event_name": "gemini_client_initialized",
                    "event_details": {"model": self._model},
                },
            )
        return self._client

    def _compute_backoff(self, attempt: int) -> float:
        jitter = random.uniform(0.0, 0.25)
        return (self._base_backoff_seconds * (2**attempt)) + jitter

    @staticmethod
    def _extract_status_code(exc: Exception) -> int | None:
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            return code
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            return status_code
        return None

    @staticmethod
    def _extract_finish_reason(response: Any) -> str | None:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None
        reason = getattr(candidates[0], "finish_reason", None)
        if reason is None:
            return None
        return getattr(reason, "name", None) or str(reason)

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int | None, int | None]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return None, None
        return (
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
        )

    def _safe_error_text(self, exc: Exception) -> str:
        secrets = [self._api_key] if self._api_key else []
        return mask_secrets(str(exc), secrets)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        temperature = (
            self._default_temperature if request.temperature is None else request.temperature
        )
        config = types.GenerateContentConfig(
            system_instruction=request.system_instruction,
            temperature=temperature,
            max_output_tokens=request.max_output_tokens,
        )

        total_attempts = self._max_retries + 1
        last_error: Exception | None = None

        for attempt in range(total_attempts):
            started = time.perf_counter()
            logger.info(
                "Sending request to Gemini API.",
                extra={
                    "event_name": "gemini_request_start",
                    "event_details": {
                        "model": self._model,
                        "attempt": attempt + 1,
                        "max_attempts": total_attempts,
                        "prompt_chars": len(request.prompt),
                    },
                },
            )
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=self._model,
                        contents=request.prompt,
                        config=config,
                    ),
                    timeout=self._timeout_seconds,
                )
            except TimeoutError as exc:
                last_error = exc
                logger.warning(
                    "Gemini API request timed out.",
                    extra={
                        "event_name": "gemini_request_timeout",
                        "event_details": {
                            "model": self._model,
                            "attempt": attempt + 1,
                            "timeout_seconds": self._timeout_seconds,
                        },
                    },
                )
                if attempt + 1 < total_attempts:
                    delay = self._compute_backoff(attempt)
                    logger.info(
                        "Retrying Gemini API request after timeout.",
                        extra={
                            "event_name": "gemini_request_retry",
                            "event_details": {"attempt": attempt + 2, "delay_seconds": round(delay, 3)},
                        },
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.error(
                    "Gemini API request exceeded timeout after all retries.",
                    extra={"event_name": "gemini_request_failed"},
                )
                raise LLMTimeoutError(
                    f"Gemini request timed out after {self._timeout_seconds}s."
                ) from exc
            except (genai_errors.APIError, ConnectionError, OSError, Exception) as exc:
                last_error = exc
                status_code = self._extract_status_code(exc)
                safe_msg = self._safe_error_text(exc)

                if status_code in {401, 403}:
                    logger.error(
                        "Gemini authentication/authorization failed.",
                        extra={
                            "event_name": "gemini_auth_failed",
                            "event_details": {"status_code": status_code},
                        },
                    )
                    raise LLMConfigurationError(
                        "Gemini API credentials were rejected by the provider."
                    ) from exc

                if status_code == 400:
                    logger.error(
                        "Gemini rejected request payload.",
                        extra={
                            "event_name": "gemini_bad_request",
                            "event_details": {"status_code": status_code, "error": safe_msg},
                        },
                    )
                    raise LLMResponseError(
                        "Gemini rejected the generation request payload."
                    ) from exc

                is_transient = status_code in _TRANSIENT_HTTP_CODES or isinstance(
                    exc, (ConnectionError, OSError)
                )
                if is_transient and attempt + 1 < total_attempts:
                    delay = self._compute_backoff(attempt)
                    logger.warning(
                        "Transient Gemini error encountered; scheduling retry.",
                        extra={
                            "event_name": "gemini_request_retry",
                            "event_details": {
                                "attempt": attempt + 2,
                                "status_code": status_code,
                                "delay_seconds": round(delay, 3),
                                "error": safe_msg,
                            },
                        },
                    )
                    await asyncio.sleep(delay)
                    continue

                logger.error(
                    "Gemini API request failed: %s",
                    safe_msg,
                    extra={
                        "event_name": "gemini_request_failed",
                        "event_details": {"status_code": status_code, "error": safe_msg},
                    },
                )
                if status_code == 429:
                    raise LLMRateLimitError(
                        "Gemini API rate limit reached. Please retry shortly."
                    ) from exc
                raise LLMError("Gemini API request failed.") from exc

            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            finish_reason = self._extract_finish_reason(response)
            if finish_reason and finish_reason.upper() in _BLOCKED_FINISH_REASONS:
                logger.warning(
                    "Gemini response blocked by safety/policy finish reason.",
                    extra={
                        "event_name": "gemini_response_blocked",
                        "event_details": {"finish_reason": finish_reason},
                    },
                )
                raise LLMResponseError(
                    f"Gemini response was blocked ({finish_reason})."
                )

            text = (getattr(response, "text", None) or "").strip()
            if not text:
                logger.error(
                    "Gemini returned an empty response.",
                    extra={
                        "event_name": "gemini_empty_response",
                        "event_details": {"finish_reason": finish_reason},
                    },
                )
                raise LLMResponseError("Gemini API returned an empty response.")

            input_tokens, output_tokens = self._extract_usage(response)
            logger.info(
                "Gemini API request completed.",
                extra={
                    "event_name": "gemini_request_complete",
                    "event_details": {
                        "model": self._model,
                        "duration_ms": elapsed_ms,
                        "finish_reason": finish_reason,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    },
                },
            )
            return LLMResponse(
                text=text,
                model=self._model,
                provider=self.provider_name,
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=elapsed_ms,
            )

        raise LLMError("Gemini API request failed unexpectedly.") from last_error

    async def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if not self.is_configured():
            return max(1, len(text) // 4)
        client = self._get_client()
        try:
            result = await asyncio.wait_for(
                client.aio.models.count_tokens(model=self._model, contents=text),
                timeout=self._timeout_seconds,
            )
            total = getattr(result, "total_tokens", None)
            if isinstance(total, int):
                return total
        except Exception as exc:
            logger.warning(
                "Falling back to local token estimate because count_tokens failed: %s",
                self._safe_error_text(exc),
                extra={"event_name": "gemini_count_tokens_fallback"},
            )
        return max(1, len(text) // 4)
