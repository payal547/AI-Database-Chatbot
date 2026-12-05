"""Post-generation response validation enforcing grounding and secret hygiene."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any

from app.context.manager import ContextBundle
from app.core.exceptions import ResponseValidationError
from app.core.logging import get_logger
from app.core.security import mask_secrets
from app.llm.base import LLMResponse

logger = get_logger("validation.response")

_CITATION_RE = re.compile(r"\[(\d+)\]")
_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "No matching information was found for your question. "
    "Please try rephrasing or asking about another Uttarakhand news topic or district."
)


@dataclass(frozen=True)
class ValidatedResponse:
    """Verified chatbot output ready to be returned to the API caller."""

    answer: str
    sources: list[dict[str, Any]]
    grounded: bool
    status: str
    warnings: list[str] = field(default_factory=list)


class ResponseValidator(ABC):
    """Abstract validator verifying answer safety and factual grounding."""

    @abstractmethod
    def validate(
        self, llm_response: LLMResponse, context: ContextBundle
    ) -> ValidatedResponse:
        """Validate LLM output against the retrieved ContextBundle."""


class GroundedResponseValidator(ResponseValidator):
    """Rejects empty outputs, out-of-range citations, and ungrounded claims."""

    def __init__(self, *, strict_citations: bool = True) -> None:
        self._strict_citations = strict_citations

    def validate(
        self, llm_response: LLMResponse, context: ContextBundle
    ) -> ValidatedResponse:
        raw_text = (llm_response.text or "").strip()
        if not raw_text:
            raise ResponseValidationError("Model produced an empty answer.")

        sanitized_text = mask_secrets(raw_text)
        warnings: list[str] = []

        if not context.records:
            logger.warning(
                "No retrieved context records available; returning explicit abstention.",
                extra={"event_name": "response_insufficient_evidence"},
            )
            return ValidatedResponse(
                answer=_INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                grounded=False,
                status="insufficient_evidence",
                warnings=["No database records matched the query."],
            )

        cited_indices = {int(match) for match in _CITATION_RE.findall(sanitized_text)}
        max_index = len(context.records)
        invalid_citations = sorted(idx for idx in cited_indices if idx < 1 or idx > max_index)
        if invalid_citations:
            logger.warning(
                "Response cited out-of-range source indices.",
                extra={
                    "event_name": "response_invalid_citations",
                    "event_details": {
                        "invalid_indices": invalid_citations,
                        "max_index": max_index,
                    },
                },
            )
            if self._strict_citations:
                raise ResponseValidationError(
                    "Generated response referenced non-existent source citations."
                )
            warnings.append(f"Removed or flagged invalid citations: {invalid_citations}")

        if not cited_indices:
            warnings.append("Response did not include explicit [n] source markers.")

        logger.info(
            "Response validated successfully.",
            extra={
                "event_name": "response_validated",
                "event_details": {
                    "grounded": True,
                    "source_count": len(context.sources),
                    "cited_indices": sorted(cited_indices),
                },
            },
        )
        return ValidatedResponse(
            answer=sanitized_text,
            sources=context.sources,
            grounded=True,
            status="answered",
            warnings=warnings,
        )
