"""Pure ASGI middleware for request ID correlation, timing logs, rate limits, and security headers."""

import json
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import get_logger, reset_request_id, set_request_id
from app.core.security import InMemoryRateLimiter, is_valid_request_id

logger = get_logger("api.http")

_SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
]


class RequestContextMiddleware:
    """Assigns X-Request-ID, logs HTTP duration/status, enforces limits, and sets security headers."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        rate_limiter: InMemoryRateLimiter,
        max_body_bytes: int = 65_536,
    ) -> None:
        self.app = app
        self._rate_limiter = rate_limiter
        self._max_body_bytes = max_body_bytes

    @staticmethod
    def _extract_header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
        target = name.lower()
        for key, value in headers:
            if key.lower() == target:
                return value.decode("latin-1").strip()
        return None

    async def _send_json_error(
        self,
        send: Send,
        *,
        status_code: int,
        error_code: str,
        message: str,
        request_id: str,
    ) -> None:
        body = json.dumps(
            {
                "status": "error",
                "error_code": error_code,
                "message": message,
                "request_id": request_id,
            }
        ).encode("utf-8")
        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"x-request-id", request_id.encode("ascii")),
            *_SECURITY_HEADERS,
        ]
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
        incoming_id = self._extract_header(raw_headers, b"x-request-id")
        request_id = incoming_id if is_valid_request_id(incoming_id) else uuid.uuid4().hex
        scope_state = scope.setdefault("state", {})
        if isinstance(scope_state, dict):
            scope_state["request_id"] = request_id
        method = scope.get("method", "GET")
        path = scope.get("path", "/")
        client_info = scope.get("client")
        client_host = client_info[0] if client_info else "127.0.0.1"

        token = set_request_id(request_id)
        started = time.perf_counter()
        status_code = 500

        logger.info(
            "Incoming HTTP request.",
            extra={
                "event_name": "api_request_start",
                "event_details": {"method": method, "path": path},
            },
        )

        try:
            content_length_raw = self._extract_header(raw_headers, b"content-length")
            if content_length_raw and content_length_raw.isdigit():
                if int(content_length_raw) > self._max_body_bytes:
                    status_code = 413
                    logger.warning(
                        "Rejected oversized request body.",
                        extra={
                            "event_name": "api_payload_too_large",
                            "event_details": {"content_length": int(content_length_raw)},
                        },
                    )
                    await self._send_json_error(
                        send,
                        status_code=413,
                        error_code="payload_too_large",
                        message="Request body exceeds maximum allowed size.",
                        request_id=request_id,
                    )
                    return

            if path == "/api/chat" and method == "POST":
                if not self._rate_limiter.allow_request(client_host):
                    status_code = 429
                    logger.warning(
                        "Rate limit exceeded for chat endpoint.",
                        extra={
                            "event_name": "api_rate_limited",
                            "event_details": {"path": path},
                        },
                    )
                    await self._send_json_error(
                        send,
                        status_code=429,
                        error_code="rate_limit_exceeded",
                        message="Too many requests. Please wait briefly before retrying.",
                        request_id=request_id,
                    )
                    return

            async def send_wrapper(message: Message) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                    headers = list(message.get("headers", []))
                    headers.append((b"x-request-id", request_id.encode("ascii")))
                    headers.extend(_SECURITY_HEADERS)
                    message["headers"] = headers
                await send(message)

            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "Completed HTTP request.",
                extra={
                    "event_name": "api_request_complete",
                    "event_details": {
                        "method": method,
                        "path": path,
                        "status_code": status_code,
                        "duration_ms": duration_ms,
                    },
                },
            )
            reset_request_id(token)
