"""Composition root wiring Phase 1 interfaces and placeholders for FastAPI."""

from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends

from app.context.conversation import ConversationContextManager
from app.context.manager import ContextManager, DefaultContextManager
from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.core.security import InMemoryRateLimiter
from app.database.connector import DatabaseConnector, PlaceholderDatabaseConnector
from app.database.sqlite import SQLiteDatabaseConnector
from app.llm.base import LLMProvider
from app.llm.gemini_provider import GeminiProvider
from app.orchestration.chat_service import ChatService
from app.query.llm_analyzer import GeminiQueryAnalyzer
from app.query.processor import DefaultQueryProcessor, QueryProcessor
from app.repositories.base import DataRepository, PlaceholderDataRepository
from app.repositories.sqlite import SQLiteDataRepository
from app.retrieval.retriever import DataRetriever, PlaceholderDataRetriever
from app.retrieval.router import RetrievalStrategyRouter
from app.retrieval.sqlite import SQLiteDataRetriever
from app.validation.response_validator import GroundedResponseValidator, ResponseValidator


@dataclass(frozen=True)
class AppContainer:
    """Holds modular services wired strictly behind abstract interfaces."""

    settings: Settings
    connector: DatabaseConnector
    repository: DataRepository
    retriever: DataRetriever
    query_processor: QueryProcessor
    strategy_router: RetrievalStrategyRouter
    context_manager: ContextManager
    conversation_manager: ConversationContextManager
    llm_provider: LLMProvider
    response_validator: ResponseValidator
    chat_service: ChatService
    rate_limiter: InMemoryRateLimiter


def _build_database_components(
    settings: Settings,
) -> tuple[DatabaseConnector, DataRepository, DataRetriever]:
    """Instantiate concrete database adapters when configured, else safe placeholders."""
    if not settings.is_database_configured:
        connector = PlaceholderDatabaseConnector()
        repository = PlaceholderDataRepository(connector=connector)
        retriever = PlaceholderDataRetriever(connector=connector, repository=repository)
        return connector, repository, retriever

    uri = settings.get_database_uri()
    db_type = (settings.database_type or "").strip().lower()
    if not db_type and uri and uri.lower().startswith(("sqlite:", "file:")):
        db_type = "sqlite"

    if db_type == "sqlite":
        if not uri:
            raise ConfigurationError(
                "DATABASE_URI must be configured when DATABASE_TYPE is set to 'sqlite'."
            )
        sqlite_connector = SQLiteDatabaseConnector(
            uri=uri,
            timeout_seconds=settings.database_timeout_seconds,
        )
        sqlite_repository = SQLiteDataRepository(connector=sqlite_connector)
        sqlite_retriever = SQLiteDataRetriever(
            connector=sqlite_connector,
            repository=sqlite_repository,
        )
        return sqlite_connector, sqlite_repository, sqlite_retriever

    raise ConfigurationError(
        f"Unsupported DATABASE_TYPE '{settings.database_type}'. Supported types: ['sqlite']."
    )


def build_app_container(settings: Settings | None = None) -> AppContainer:
    """Construct a fresh service container for the supplied or loaded settings."""
    resolved = settings or get_settings()
    connector, repository, retriever = _build_database_components(resolved)
    query_processor = DefaultQueryProcessor(max_query_length=resolved.max_query_length)
    strategy_router = RetrievalStrategyRouter()
    context_manager = DefaultContextManager(max_context_chars=resolved.max_context_chars)
    conversation_manager = ConversationContextManager()
    llm_provider = GeminiProvider(
        api_key=resolved.gemini_api_key,
        model=resolved.gemini_model,
        timeout_seconds=resolved.gemini_timeout_seconds,
        max_retries=resolved.gemini_max_retries,
        default_temperature=resolved.gemini_temperature,
    )
    query_analyzer = GeminiQueryAnalyzer(llm_provider=llm_provider)
    response_validator = GroundedResponseValidator(strict_citations=True)
    chat_service = ChatService(
        connector=connector,
        query_processor=query_processor,
        strategy_router=strategy_router,
        retriever=retriever,
        context_manager=context_manager,
        llm_provider=llm_provider,
        response_validator=response_validator,
        conversation_manager=conversation_manager,
        query_analyzer=query_analyzer,
        default_temperature=resolved.gemini_temperature,
    )
    rate_limiter = InMemoryRateLimiter(
        max_requests=resolved.rate_limit_per_minute,
        window_seconds=60.0,
    )
    return AppContainer(
        settings=resolved,
        connector=connector,
        repository=repository,
        retriever=retriever,
        query_processor=query_processor,
        strategy_router=strategy_router,
        context_manager=context_manager,
        conversation_manager=conversation_manager,
        llm_provider=llm_provider,
        response_validator=response_validator,
        chat_service=chat_service,
        rate_limiter=rate_limiter,
    )


@lru_cache(maxsize=1)
def get_app_container() -> AppContainer:
    """Return the cached singleton service container."""
    return build_app_container()


def clear_container_cache() -> None:
    """Clear the cached container (primarily for isolated tests)."""
    get_app_container.cache_clear()


def get_chat_service(
    container: AppContainer = Depends(get_app_container),
) -> ChatService:
    """FastAPI dependency returning the ChatService orchestrator."""
    return container.chat_service
