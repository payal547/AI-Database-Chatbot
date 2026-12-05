"""Compatibility module delegating RAG pipeline contracts to ChatService."""

from app.core.exceptions import PipelineNotReadyError
from app.orchestration.chat_service import ChatResult, ChatService, PipelineReadiness

RAGPipeline = ChatService
RAGResult = ChatResult

__all__ = [
    "PipelineNotReadyError",
    "PipelineReadiness",
    "RAGPipeline",
    "RAGResult",
]
