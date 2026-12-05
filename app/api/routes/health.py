"""Health-check endpoint reporting application, Gemini, database, and chatbot readiness."""

from fastapi import APIRouter, Depends

from app.api.dependencies import AppContainer, get_app_container
from app.api.schemas import DatabaseHealthResponse, HealthResponse
from app.core.logging import get_logger, get_request_id

router = APIRouter(tags=["health"])
logger = get_logger("api.health")


def build_health_response(container: AppContainer) -> HealthResponse:
    """Build a truthful health payload distinguishing all four system readiness states."""
    db_status = container.connector.health_check()
    readiness = container.chat_service.get_readiness()
    request_id = get_request_id()

    logger.info(
        "Health status inspected.",
        extra={
            "event_name": "health_checked",
            "event_details": {
                "application_ready": readiness.application_ready,
                "gemini_configured": readiness.gemini_configured,
                "database_connected": readiness.database_connected,
                "retriever_ready": readiness.retriever_ready,
                "chatbot_ready": readiness.chatbot_ready,
            },
        },
    )
    return HealthResponse(
        status="ok",
        request_id=request_id,
        app_name=container.settings.app_name,
        environment=container.settings.app_env,
        phase=readiness.phase,
        application_ready=readiness.application_ready,
        gemini_configured=readiness.gemini_configured,
        gemini_model=container.settings.gemini_model,
        database=DatabaseHealthResponse(
            connected=db_status.connected,
            status=db_status.status,
            source_type=db_status.source_type,
            message=db_status.message,
        ),
        chatbot_ready=readiness.chatbot_ready,
        rag_ready=readiness.chatbot_ready,
    )


@router.get("/health", response_model=HealthResponse, summary="Check backend and setup status")
async def health_check(
    container: AppContainer = Depends(get_app_container),
) -> HealthResponse:
    """Return service health and honest component readiness."""
    return build_health_response(container)
