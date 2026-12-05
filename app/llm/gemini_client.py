"""Backwards-compatible Gemini client alias delegating to GeminiProvider."""

from app.core.exceptions import LLMConfigurationError, LLMError
from app.llm.base import LLMRequest
from app.llm.gemini_provider import GeminiProvider

GeminiConfigurationError = LLMConfigurationError
GeminiGenerationError = LLMError


class GeminiClient(GeminiProvider):
    """Compatibility wrapper exposing generate_answer over GeminiProvider."""

    async def generate_answer(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        response = await self.generate(
            LLMRequest(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
            )
        )
        return response.text
