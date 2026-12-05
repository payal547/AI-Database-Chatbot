"""Chat endpoint delegating user questions to ChatService."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_chat_service
from app.api.schemas import ChatRequest, ChatResponse, ChatSource
from app.orchestration.chat_service import ChatService

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Submit a natural language question to the database chatbot",
)
async def chat(
    payload: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Validate and execute a chatbot request via ChatService."""
    result = await chat_service.execute(payload.message, session_id=payload.session_id)
    return ChatResponse(
        status=result.status,  # type: ignore[arg-type]
        answer=result.answer,
        sources=[ChatSource(**source) for source in result.sources],
        model=result.model,
        provider=result.provider,
        grounded=result.grounded,
        request_id=result.request_id,
        warnings=result.warnings,
        session_id=result.session_id,
        query_understanding=result.query_understanding,
    )
