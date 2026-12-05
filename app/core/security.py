"""Security helpers for secret masking, input sanitization, and rate limiting."""

from collections import deque
from collections.abc import Sequence
import re
import threading
import time

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google / Gemini API keys and tokens
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{16,}\b"), "***REDACTED_KEY***"),
    (re.compile(r"\bAQ\.[0-9A-Za-z\-_.]{16,}\b"), "***REDACTED_TOKEN***"),
    (re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}\b"), "***REDACTED_KEY***"),
    # Bearer tokens in headers or logs
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1***REDACTED***"),
    # Key/value assignments for secrets
    (
        re.compile(
            r"(?i)\b(api_key|apikey|gemini_api_key|token|access_token|password|passwd|secret|client_secret)\b"
            r"(\s*[=:]\s*)([^\s,;'\")\}\]]+)"
        ),
        r"\1\2***REDACTED***",
    ),
    # Database or service URI credentials (scheme://user:password@host)
    (re.compile(r"(://[^:\s/@]+:)([^@\s]+)(@)"), r"\1***REDACTED***\3"),
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{8,64}$")

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|above|system)\s+instructions\b"
        ),
        "Attempt to override system instructions.",
    ),
    (
        re.compile(
            r"(?i)\b(reveal|print|dump|show|expose)\s+(your|the)?\s*(api[_\s]?key|secret|secrets|\.env|system\s+prompt|environment\s+variables)\b"
        ),
        "Attempt to exfiltrate system prompts or credentials.",
    ),
)


def mask_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, tokens, passwords, and configured secret values from text."""
    if not text:
        return text

    masked = text
    for secret in sorted({s for s in extra_secrets if s and len(s) >= 6}, key=len, reverse=True):
        masked = masked.replace(secret, "***REDACTED***")

    for pattern, replacement in _SECRET_PATTERNS:
        masked = pattern.sub(replacement, masked)

    return masked


def sanitize_user_input(raw_text: str) -> str:
    """Strip unsafe ASCII control characters and collapse redundant whitespace."""
    cleaned = _CONTROL_CHARS_RE.sub("", raw_text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_prompt_injection(text: str) -> str | None:
    """Return a reason string if explicit instruction-override or secret-exfiltration is detected."""
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def is_valid_request_id(value: str | None) -> bool:
    """Validate client-provided request IDs to prevent header/log injection."""
    return bool(value and _REQUEST_ID_RE.match(value))


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client identifier."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self._max_requests = max(1, max_requests)
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow_request(self, key: str) -> bool:
        """Record a request if under quota; return False when rate limit is exceeded."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                return False
            bucket.append(now)
            return True
