"""Centralized FastAPI exception handlers returning sanitized responses with request IDs."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.exceptions import AppError, PipelineNotReadyError
from app.core.logging import get_logger, get_request_id, reset_request_id, set_request_id

logger = get_logger("api.exceptions")

_BASE_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _resolve_request_id(request: Request) -> str:
    """Resolve request_id from ASGI state or active ContextVar."""
    state_id = getattr(request.state, "request_id", None)
    if isinstance(state_id, str) and state_id:
        return state_id
    return get_request_id()


def register_exception_handlers(app: FastAPI) -> None:
    """Register domain, validation, HTTP, and fallback exception handlers on FastAPI."""

    @app.exception_handler(PipelineNotReadyError)
    async def handle_pipeline_not_ready(
        request: Request, exc: PipelineNotReadyError
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        readiness = exc.readiness
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "not_ready",
                "error_code": exc.error_code,
                "message": exc.message,
                "request_id": request_id,
                "phase": readiness.phase,
                "application_ready": readiness.application_ready,
                "database_connected": readiness.database_connected,
                "retriever_ready": readiness.retriever_ready,
                "gemini_configured": readiness.gemini_configured,
                "chatbot_ready": readiness.chatbot_ready,
                "rag_ready": readiness.chatbot_ready,
            },
        )

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        request_id = _resolve_request_id(request)
        log_fn = logger.warning if exc.status_code < 500 else logger.error
        log_fn(
            "Application error handled: %s",
            exc.message,
            extra={
                "event_name": "api_app_error",
                "event_details": {
                    "error_code": exc.error_code,
                    "status_code": exc.status_code,
                },
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error_code": exc.error_code,
                "message": exc.message,
                "request_id": request_id,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.warning(
            "Request schema validation failed.",
            extra={
                "event_name": "api_validation_error",
                "event_details": {"error_count": len(exc.errors())},
            },
        )
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error_code": "request_validation_error",
                "message": "Invalid request payload.",
                "detail": exc.errors(),
                "request_id": request_id,
            },
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.warning(
            "HTTP exception returned.",
            extra={
                "event_name": "api_http_exception",
                "event_details": {"status_code": exc.status_code},
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error_code": "http_error",
                "detail": exc.detail,
                "message": str(exc.detail),
                "request_id": request_id,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, _exc: Exception) -> JSONResponse:
        request_id = _resolve_request_id(request)
        token = set_request_id(request_id)
        try:
            logger.exception(
                "Unhandled internal server exception.",
                extra={"event_name": "api_unhandled_exception"},
            )
        finally:
            reset_request_id(token)
        return JSONResponse(
            status_code=500,
            headers={"X-Request-ID": request_id, **_BASE_SECURITY_HEADERS},
            content={
                "status": "error",
                "error_code": "internal_server_error",
                "message": "An unexpected internal error occurred.",
                "request_id": request_id,
            },
        )
