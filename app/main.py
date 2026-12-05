"""FastAPI application entry point with logging, middleware, exception handlers, and lifespan."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.dependencies import (
    AppContainer,
    build_app_container,
    get_app_container,
)
from app.api.exception_handlers import register_exception_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.routes.chat import router as chat_router
from app.api.routes.health import build_health_response, router as health_router
from app.api.schemas import HealthResponse
from app.core.config import Settings, get_settings
from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import configure_logging, get_logger, shutdown_logging
from app.core.network import (
    build_server_urls,
    detect_lan_ipv4,
    format_startup_urls_banner,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
logger = get_logger("main")


def create_app(
    *,
    settings: Settings | None = None,
    container: AppContainer | None = None,
    include_console_logs: bool = True,
) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_container = container or (
        build_app_container(settings) if settings is not None else get_app_container()
    )
    resolved_settings = resolved_container.settings

    configure_logging(
        resolved_settings,
        extra_secrets=resolved_settings.get_secret_values(),
        include_console=include_console_logs,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if resolved_settings.is_database_configured and not resolved_container.connector.is_connected():
            try:
                resolved_container.connector.connect()
                setter = getattr(resolved_container.query_processor, "set_schema_catalog", None)
                if callable(setter):
                    setter(resolved_container.connector.get_schema_catalog())
            except DatabaseUnavailableError as exc:
                logger.error(
                    "Database connection failed during application startup: %s",
                    exc.message,
                    extra={
                        "event_name": "database_connect_failed",
                        "event_details": {"database_type": resolved_settings.database_type},
                    },
                )

        readiness = resolved_container.chat_service.get_readiness()
        active_lan_ip = detect_lan_ipv4()
        local_url, network_url = build_server_urls(
            resolved_settings.app_port, lan_ip=active_lan_ip
        )
        logger.info(
            "Application startup complete.",
            extra={
                "event_name": "app_startup",
                "event_details": {
                    "app_name": resolved_settings.app_name,
                    "environment": resolved_settings.app_env,
                    "host": resolved_settings.app_host,
                    "port": resolved_settings.app_port,
                    "local_url": local_url,
                    "network_url": network_url,
                    "application_ready": readiness.application_ready,
                    "gemini_configured": readiness.gemini_configured,
                    "database_connected": readiness.database_connected,
                    "retriever_ready": readiness.retriever_ready,
                    "chatbot_ready": readiness.chatbot_ready,
                },
            },
        )
        if include_console_logs:
            print(
                format_startup_urls_banner(
                    resolved_settings.app_port,
                    bind_host=resolved_settings.app_host,
                    lan_ip=active_lan_ip,
                ),
                flush=True,
            )
        try:
            yield
        finally:
            resolved_container.connector.disconnect()
            logger.info(
                "Application shutdown complete.",
                extra={"event_name": "app_shutdown"},
            )
            shutdown_logging()

    application = FastAPI(
        title=resolved_settings.app_name,
        version="0.2.0",
        description="Modular FastAPI + Google Gemini database chatbot (Phase 1 Hardened Core).",
        lifespan=lifespan,
    )

    application.dependency_overrides[get_app_container] = lambda: resolved_container

    startup_lan_ip = detect_lan_ipv4()
    cors_candidates = [
        *resolved_settings.cors_allowed_origins,
        f"http://127.0.0.1:{resolved_settings.app_port}",
        f"http://localhost:{resolved_settings.app_port}",
    ]
    if startup_lan_ip:
        cors_candidates.append(f"http://{startup_lan_ip}:{resolved_settings.app_port}")
    cors_origins = list(dict.fromkeys(cors_candidates))

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=(
            r"^https?://(localhost|127\.0\.0\.1|"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})(:\d+)?$"
        ),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    application.add_middleware(
        RequestContextMiddleware,
        rate_limiter=resolved_container.rate_limiter,
    )

    register_exception_handlers(application)

    application.include_router(health_router, prefix="/api")
    application.include_router(chat_router, prefix="/api")

    @application.get("/health", response_model=HealthResponse, include_in_schema=False)
    async def root_health_check(
        active_container: AppContainer = Depends(get_app_container),
    ) -> HealthResponse:
        """Convenience alias for checking service health at /health."""
        return build_health_response(active_container)

    if FRONTEND_DIR.exists():
        application.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            """Serve the local development chatbot UI."""
            return FileResponse(FRONTEND_DIR / "index.html")

    return application


app = create_app()


def run_server() -> None:
    """Start the Uvicorn development server bound to 0.0.0.0 on the configured port."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
    )


if __name__ == "__main__":
    run_server()
