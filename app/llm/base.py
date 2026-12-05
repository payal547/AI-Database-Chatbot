"""Provider-independent LLM abstraction interfaces and data contracts."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LLMRequest:
    """Normalized generation request passed to any LLM provider."""

    prompt: str
    system_instruction: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized generation response returned by any LLM provider."""

    text: str
    model: str
    provider: str
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None


class LLMProvider(ABC):
    """Abstract contract isolating the application from specific LLM vendor SDKs."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the identifier of the backing LLM provider."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model name."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True only when required credentials and settings are present."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a generation request and return a normalized LLMResponse."""

    @abstractmethod
    async def count_tokens(self, text: str) -> int:
        """Estimate or compute token count for the given text."""
