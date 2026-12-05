"""Query validation, sanitization, multilingual NLU, entity extraction, and intent classification."""

from abc import ABC, abstractmethod
import re
from typing import Any

from app.core.exceptions import SecurityViolationError, ValidationError
from app.core.logging import get_logger
from app.core.security import detect_prompt_injection, sanitize_user_input
from app.database.schema import SchemaCatalog
from app.query.models import ProcessedQuery, QueryIntent
from app.query.normalizer import build_schema_entity_index, normalize_and_correct

logger = get_logger("query.processor")

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "did",
    "for", "from", "give", "how", "i", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "please", "show", "tell", "that", "the", "this", "those",
    "these", "them", "they", "there", "to", "what", "when", "where", "which",
    "who", "with", "you", "your", "about", "all", "any", "some", "have", "has",
    "ke", "ki", "ka", "ko", "me", "mein", "se", "aur", "hai", "hain", "kya",
    "ne", "par", "pe", "tak", "kis", "kisi", "kaun", "kon", "kaha", "kahan",
    "kab", "kaise", "kyu", "kyon", "liye", "wala", "wali", "wale", "ho",
    "hua", "hui", "hue", "tha", "thi", "batao", "bataiye", "dikhao", "karo", "chahiye",
    "का", "के", "की", "को", "में", "से", "और", "है", "हैं", "क्या", "करो",
    "बताओ", "दिखाओ", "ने", "पर", "तक", "किस", "कैसे", "क्यों", "लिए", "था", "थी", "थे",
}

_GREETING_EXACT = {
    "hi", "hello", "hey", "hii", "hlo", "hola", "namaste", "namaskar",
    "good morning", "good afternoon", "good evening", "thanks", "thank you",
    "thx", "shukriya", "dhanyavad", "bye", "goodbye", "ok", "okay",
    "नमस्ते", "नमस्कार", "धन्यवाद", "शुक्रिया",
}
_HELP_PATTERNS = (
    re.compile(r"(?i)^\s*(who\s+are\s+you|what\s+can\s+you\s+do|help|how\s+are\s+you|kaise\s+ho)\b"),
    re.compile(r"(?i)\b(namaste|namaskar)\b.*\b(help|madad|batao|kar\s+sakte|kaise\s+ho|kya\s+kar)\b"),
    re.compile(r"(नमस्ते|नमस्कार).*(क्या\s+कर\s+सकते|मदद|कैसे\s+हो|कैसे\s+हैं)"),
    re.compile(r"^\s*(?:आप\s+क्या\s+कर\s+सकते\s+हैं|आप\s+कौन\s+हैं|मदद\s+करो|मदद\s+चाहिए)\s*[?!।.]*$"),
)

_AGGREGATION_TERMS = (
    "count", "total", "sum", "average", "avg", "mean", "how many",
    "breakdown", "distribution", "percentage", "proportion",
    "kitne", "kitni", "kitna", "kul", "ausat",
    "कितने", "कितनी", "कितना", "कुल", "औसत",
)
_RANKING_DESC_TERMS = (
    "top", "highest", "most", "largest", "biggest", "maximum", "max", "best",
    "sabse jyada", "sabse zyada", "sabse bada", "sabse adhik", "zyada", "jyada",
    "सबसे ज्यादा", "सबसे अधिक", "सबसे बड़ा", "शीर्ष",
)
_RANKING_ASC_TERMS = (
    "lowest", "least", "smallest", "minimum", "min", "bottom", "fewest",
    "sabse kam", "sabse chhota", "सबसे कम", "सबसे छोटा",
)
_COMPARISON_TERMS = (
    "compare", "comparison", "difference", "versus", "vs", "between",
    "tulna", "antar", "तुलना", "अंतर", "बनाम",
)
_LOOKUP_PREFIXES = (
    "what is", "who is", "find", "get", "list", "show", "fetch", "lookup",
    "give me", "tell me", "search", "summarize", "explain",
)

_UNAVAILABLE_CONCEPTS: dict[str, tuple[str, ...]] = {
    "population": ("population", "jansankhya", "abadi", "जनसंख्या", "आबादी"),
    "area": ("area", "kshetrafal", "square km", "sq km", "क्षेत्रफल"),
    "gdp": ("gdp", "economy", "revenue", "income", "budget", "अर्थव्यवस्था", "आय"),
    "literacy_rate": ("literacy", "literate", "saksharta", "साक्षरता"),
    "stock_price": ("stock price", "share price", "stock market", "nifty", "sensex"),
    "pincode": ("pincode", "pin code", "postal code"),
}

_MONTH_MAP = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}

_FOLLOWUP_PRONOUNS = {
    "it", "its", "they", "them", "those", "that", "there", "these",
    "iska", "iski", "iske", "uska", "uski", "uske", "unme", "usme", "waha", "wahan",
    "इसका", "इसकी", "इसके", "उसका", "उसकी", "उसके", "उनमें", "उसमें", "वहां",
}

_UTTARAKHAND_ALIASES = ("uttarakhand", "उत्तराखंड", "उत्तराखण्ड")

_SOURCE_META_RE = re.compile(
    r"(?:"
    r"\bwhere\s+(?:did|do|does|is)\s+(?:all\s+)?(?:this|these|the|your)?\s*"
    r"(?:data|info|information|news|articles?|numbers?|facts?|stats?|statistics|answers?)?\s*"
    r"(?:come\s+from|from|sourced|based)\b"
    r"|\bhow\s+do\s+you\s+know\b"
    r"|\b(?:what|which)\s+(?:are\s+|is\s+)?(?:the|your)?\s*(?:actual\s+|exact\s+)?(?:data\s+)?"
    r"(?:sources?|references?|citations?|dataset|data\s+source|database)\b"
    r"|\b(?:show|list|give|share|explain|tell|cite|name|mention|provide)\s+(?:me\s+)?(?:the|your)?\s*"
    r"(?:actual\s+|exact\s+)?(?:data\s+)?(?:sources?|references?|citations?|dataset)\b"
    r"|^\s*(?:sources?|references?)\s*[?.!]*$"
    r"|\b(?:source\s+kya\s+hai|kis\s+source|kahan\s+se\s+(?:aaya|aayi|mila|mili|liya)|data\s+kahan\s+se|kis\s+dataset)\b"
    r"|स्रोत|कहाँ\s+से\s+(?:मिली|आया|आई|लिया)|किस\s+डेटासेट"
    r")",
    re.IGNORECASE,
)
_ANALYTICAL_SOURCE_RE = re.compile(
    r"\b(?:most\s+articles|top\s+\d*\s*sources?|by\s+source|count\s+by\s+source|compare\s+.*\bsource|gnews|rss|city_archive)\b",
    re.IGNORECASE,
)
_TECH_DETAIL_RE = re.compile(
    r"(?:"
    r"\b(?:sql\s+quer(?:y|ies)|rag\s+pipeline|embeddings?|vector\s+db|database\s+schema|"
    r"table\s+schema|table\s+names?|column\s+names?|which\s+tables?|what\s+tables?|"
    r"what\s+columns?|which\s+columns?|internal\s+architecture|retrieval\s+pipeline)\b"
    r"|कौन\s+से\s+कॉलम|टेबल\s+का\s+नाम|स्कीमा"
    r")",
    re.IGNORECASE,
)


def _detect_meta_requests(raw_text: str, canonical_text: str) -> tuple[bool, bool]:
    asks_tech = bool(_TECH_DETAIL_RE.search(raw_text) or _TECH_DETAIL_RE.search(canonical_text))
    raw_source_hit = bool(_SOURCE_META_RE.search(raw_text) or _SOURCE_META_RE.search(canonical_text))
    if raw_source_hit and _ANALYTICAL_SOURCE_RE.search(canonical_text) and not asks_tech:
        # e.g. "Which source has the most articles?" -> column distribution query
        asks_sources = False
    else:
        asks_sources = raw_source_hit
    return asks_sources, asks_tech


def _contains_phrase(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    if phrase.isascii():
        return bool(re.search(rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])", text))
    return phrase in text


class QueryProcessor(ABC):
    """Abstract interface for sanitizing and understanding natural-language user queries."""

    @abstractmethod
    def process(self, raw_query: str) -> ProcessedQuery:
        """Validate, normalize, screen, and classify a user query."""


class DefaultQueryProcessor(QueryProcessor):
    """Multilingual schema-aware query processor enforcing security bounds and structured NLU."""

    def __init__(
        self,
        max_query_length: int = 2000,
        schema_catalog: SchemaCatalog | None = None,
    ) -> None:
        self._max_query_length = max_query_length
        self._schema_catalog = schema_catalog
        self._entity_index = build_schema_entity_index(schema_catalog)

    def set_schema_catalog(self, catalog: SchemaCatalog | None) -> None:
        """Attach or refresh the live SchemaCatalog for schema-aware entity extraction."""
        self._schema_catalog = catalog
        self._entity_index = build_schema_entity_index(catalog)

    @property
    def schema_catalog(self) -> SchemaCatalog | None:
        """Return currently attached SchemaCatalog, if any."""
        return self._schema_catalog

    @staticmethod
    def _extract_keywords(text: str) -> tuple[str, ...]:
        tokens = re.findall(r"[A-Za-z0-9_]+|[\u0900-\u097F]+", text.lower())
        seen: list[str] = []
        for token in tokens:
            if len(token) >= 2 and token not in _STOP_WORDS and token not in seen:
                seen.append(token)
        return tuple(seen[:24])

    def _check_conversational(self, normalized: str, canonical: str, language: str) -> str | None:
        stripped = re.sub(r"[!?.।,]+", "", canonical).strip()
        is_greeting = stripped in _GREETING_EXACT or any(
            p.search(canonical) for p in _HELP_PATTERNS
        )
        if not is_greeting:
            return None

        if any(w in stripped for w in ("thanks", "thank you", "thx", "shukriya", "dhanyavad", "धन्यवाद", "शुक्रिया")):
            if language in {"hi", "hinglish", "mixed"}:
                return "आपका स्वागत है! अगर कोई और सवाल हो तो बेझिझक पूछें।"
            return "You're welcome! Let me know if there's anything else you'd like to explore."

        if language in {"hi", "mixed"}:
            return (
                "नमस्ते! मैं आपकी किस तरह मदद कर सकता हूँ? आप उत्तराखंड की खबरों, जिलों, प्रमुख विषयों, "
                "प्रकाशकों या किसी खास घटना के बारे में हिंदी, इंग्लिश या हिंग्लिश में पूछ सकते हैं।"
            )
        if language == "hinglish":
            return (
                "Namaste! Bataiye main aapki kya madad kar sakta hoon? Aap Uttarakhand ki news, "
                "districts, topics, publishers ya kisi event ke baare mein Hindi, English ya Hinglish mein pooch sakte hain."
            )
        return (
            "Hello! How can I help you today? Feel free to ask about Uttarakhand news coverage—"
            "such as districts, topics, publishers, trends, or specific events—in English, Hindi, or Hinglish."
        )

    def _extract_entities(self, canonical_text: str) -> dict[str, list[str]]:
        col_values: dict[str, dict[str, list[str]]] = self._entity_index.get("column_values", {})
        extracted: dict[str, list[str]] = {}

        for col_name, value_aliases in col_values.items():
            matched_vals: list[tuple[int, str]] = []
            for canonical_val, aliases in value_aliases.items():
                best_pos: int | None = None
                for alias in aliases:
                    if not alias:
                        continue
                    if _contains_phrase(canonical_text, alias):
                        pos = canonical_text.find(alias)
                        if best_pos is None or pos < best_pos:
                            best_pos = pos
                if best_pos is not None:
                    matched_vals.append((best_pos, canonical_val))
            if matched_vals:
                matched_vals.sort(key=lambda item: item[0])
                extracted[col_name] = [val for _, val in matched_vals]

        # Track state-level subject if Uttarakhand is mentioned
        if any(_contains_phrase(canonical_text, alias) for alias in _UTTARAKHAND_ALIASES):
            extracted.setdefault("location", [])
            if "Uttarakhand" not in extracted["location"]:
                extracted["location"].append("Uttarakhand")

        return extracted

    @staticmethod
    def _extract_time_range(canonical_text: str) -> dict[str, str] | None:
        # Explicit YYYY-MM-DD or YYYY-MM
        iso_month = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", canonical_text)
        if iso_month:
            ym = f"{iso_month.group(1)}-{iso_month.group(2)}"
            return {"prefix": ym, "label": ym}

        # Month name + optional year (default 2026 if matching dataset year, or prefix match)
        for month_name, month_num in _MONTH_MAP.items():
            match = re.search(rf"\b{month_name}\b(?:\s+(20\d{{2}}))?", canonical_text)
            if match:
                year = match.group(1)
                if year:
                    ym = f"{year}-{month_num}"
                    return {"prefix": ym, "label": f"{month_name.title()} {year}"}
                return {"month_suffix": f"-{month_num}-", "label": month_name.title()}

        if any(_contains_phrase(canonical_text, tok) for tok in ("latest", "recent", "newest", "हाल", "ताजा")):
            return {"relative": "latest", "label": "latest"}
        return None

    def _detect_group_by(
        self, canonical_text: str, *, asks_about_sources: bool = False
    ) -> str | None:
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("district", "districts", "jila", "jile", "zila", "जिला", "जिले", "जिलों")
        ):
            return "districts"
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("aspect", "aspects", "topic", "topics", "category", "categories", "विषय", "मुद्दे")
        ):
            return "aspects"
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("publisher", "publishers", "newspaper", "newspapers", "media", "outlet", "akhbar", "patrika", "अखबार", "प्रकाशक")
        ):
            return "publisher"
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("sentiment", "sentiments", "tone", "भावना")
        ):
            return "sentiment_label"
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("language", "languages", "bhasha", "भाषा")
        ):
            return "language"
        if any(
            _contains_phrase(canonical_text, term)
            for term in ("month", "months", "monthly", "timeline", "trend", "mahine")
        ):
            return "month"
        if not asks_about_sources and any(
            _contains_phrase(canonical_text, term) for term in ("source", "sources")
        ):
            return "source_name"
        if any(_contains_phrase(canonical_text, term) for term in ("discovery",)):
            return "discovery"
        return None

    @staticmethod
    def _extract_ranking(canonical_text: str, group_by: str | None) -> dict[str, Any] | None:
        top_match = re.search(r"\b(?:top|first|best)\s+(\d{1,2})\b", canonical_text)
        bottom_match = re.search(r"\b(?:bottom|last|lowest)\s+(\d{1,2})\b", canonical_text)
        is_desc = bool(top_match) or any(_contains_phrase(canonical_text, t) for t in _RANKING_DESC_TERMS)
        is_asc = bool(bottom_match) or any(_contains_phrase(canonical_text, t) for t in _RANKING_ASC_TERMS)

        if not (is_desc or is_asc):
            return None

        limit = 1
        order = "desc"
        if top_match:
            limit = max(1, min(20, int(top_match.group(1))))
        elif bottom_match:
            limit = max(1, min(20, int(bottom_match.group(1))))
            order = "asc"
        elif is_asc and not is_desc:
            order = "asc"
        elif any(_contains_phrase(canonical_text, p) for p in ("districts", "publishers", "topics", "aspects")):
            # Plural ranking without explicit number (e.g. "top districts") defaults to 5
            if "top" in canonical_text or "sabse" in canonical_text:
                limit = 5

        metric = "article_count"
        if "word" in canonical_text or "longest" in canonical_text:
            metric = "word_count"
        elif "sentiment score" in canonical_text or "score" in canonical_text:
            metric = "sentiment_score"

        return {
            "order": order,
            "limit": limit,
            "metric": metric,
            "target": group_by,
        }

    def _detect_unavailable_fields(self, canonical_text: str, entities: dict[str, list[str]]) -> tuple[str, ...]:
        existing_cols = set()
        if self._schema_catalog is not None:
            for tbl in self._schema_catalog.tables:
                existing_cols.update(c.lower() for c in tbl.column_names)

        # When running with no SchemaCatalog attached, only flag unambiguous census/macro metrics
        # if paired with a recognized geographical entity (e.g. Uttarakhand or a district) or
        # unequivocally non-DB concepts like population/GDP/literacy/area.
        found: list[str] = []
        for concept, aliases in _UNAVAILABLE_CONCEPTS.items():
            if concept in existing_cols:
                continue
            if concept == "gdp" and "revenue" in canonical_text and self._schema_catalog is None:
                continue
            if concept == "area" and not (
                entities.get("districts") or entities.get("location") or _contains_phrase(canonical_text, "district")
            ):
                continue
            if any(_contains_phrase(canonical_text, alias) for alias in aliases):
                found.append(concept)
        return tuple(found)

    def _extract_search_terms(
        self,
        canonical_text: str,
        keywords: tuple[str, ...],
        entities: dict[str, list[str]],
        group_by: str | None,
        *,
        asks_about_sources: bool = False,
    ) -> tuple[str, ...]:
        # Remove words that merely represent matched column names, operator cues, or matched entity aliases
        skip_terms = set(_STOP_WORDS) | {
            "count", "total", "many", "much", "average", "avg", "mean", "ausat", "sum", "min", "max",
            "breakdown", "distribution", "percentage", "proportion",
            "number", "most", "least", "fewest", "best", "worst",
            "top", "bottom", "highest", "lowest", "largest", "smallest", "biggest",
            "compare", "comparison", "difference", "versus", "vs", "between",
            "complete", "full", "detail", "details", "information", "summary",
            "overview", "database", "table", "tables", "column", "columns",
            "schema", "article", "articles", "news", "story", "stories", "record",
            "records", "rows", "data", "district", "districts", "jila", "jile",
            "publisher", "publishers", "sentiment", "sentiments", "language",
            "languages", "topic", "topics", "aspect", "aspects", "uttarakhand",
            "coverage", "kitne", "kitni", "kitna", "sabse", "jyada", "zyada", "kam", "kul",
            "tulna", "example", "examples", "mention", "mentions", "mentioned",
            "published", "publish", "word", "score", "across", "only",
            "कितने", "कितनी", "कितना", "कुल", "औसत", "सबसे", "ज्यादा", "बड़ा", "कम",
            "जिले", "जिला", "खबर", "खबरें", "लेख", "समाचार", "तुलना", "उत्तराखंड",
            "डेटाबेस", "किस", "की", "हैं", "है", "हुए", "या", "करो", "दो",
        }
        if asks_about_sources:
            skip_terms.update(
                {
                    "source", "sources", "dataset", "datasets", "reference", "references",
                    "citation", "citations", "jaankari", "jankari", "info", "mila",
                    "mili", "aaya", "aayi", "come", "स्रोत", "जानकारी", "डेटासेट",
                }
            )
        # Skip aliases already captured in structured entity filters
        for col, vals in entities.items():
            if col == "location":
                continue
            for val in vals:
                for tok in re.findall(r"[A-Za-z0-9_]+|[\u0900-\u097F]+", val.lower()):
                    skip_terms.add(tok)
                for alias in self._entity_index.get("column_values", {}).get(col, {}).get(val, []):
                    for tok in re.findall(r"[A-Za-z0-9_]+|[\u0900-\u097F]+", alias.lower()):
                        skip_terms.add(tok)

        terms: list[str] = []
        for kw in keywords:
            if kw in skip_terms or kw.isdigit():
                continue
            if kw in _MONTH_MAP:
                continue
            terms.append(kw)
        return tuple(terms[:8])

    def process(self, raw_query: str) -> ProcessedQuery:
        if not isinstance(raw_query, str):
            raise ValidationError("Query must be a text string.")

        normalized = sanitize_user_input(raw_query)
        if not normalized:
            raise ValidationError("Question must not be empty.")

        if len(normalized) > self._max_query_length:
            raise ValidationError(
                f"Question exceeds maximum allowed length of {self._max_query_length} characters."
            )

        injection_reason = detect_prompt_injection(normalized)
        if injection_reason:
            logger.warning(
                "Blocked suspicious prompt-injection pattern.",
                extra={
                    "event_name": "query_security_blocked",
                    "event_details": {"reason": injection_reason},
                },
            )
            raise SecurityViolationError(
                "Query rejected because it violates assistant security boundaries."
            )

        norm_result = normalize_and_correct(normalized, entity_index=self._entity_index)
        canonical = norm_result.canonical_text
        language = norm_result.language
        keywords = self._extract_keywords(canonical)

        # 1. Conversational fast-path (no DB retrieval needed)
        conv_reply = self._check_conversational(normalized, canonical, language)
        if conv_reply is not None:
            return ProcessedQuery(
                original_text=raw_query,
                normalized_text=normalized,
                intent=QueryIntent.CONVERSATIONAL,
                keywords=keywords,
                language=language,
                canonical_text=canonical,
                is_conversational=True,
                conversational_reply=conv_reply,
                confidence=1.0,
                corrections=norm_result.corrections,
            )

        # 2. Structured slot extraction
        asks_about_sources, asks_technical_details = _detect_meta_requests(normalized, canonical)
        entities = self._extract_entities(canonical)
        time_range = self._extract_time_range(canonical)
        group_by = self._detect_group_by(canonical, asks_about_sources=asks_about_sources)
        ranking = self._extract_ranking(canonical, group_by)
        unavailable_fields = self._detect_unavailable_fields(canonical, entities)
        search_terms = self._extract_search_terms(
            canonical,
            keywords,
            entities,
            group_by,
            asks_about_sources=asks_about_sources,
        )

        # Build filter dictionary from structured entities + time_range
        filters: dict[str, Any] = {}
        for col_name, vals in entities.items():
            if col_name != "location" and vals:
                filters[col_name] = list(vals)
        if time_range:
            filters["time_range"] = time_range

        # Comparison targets (2+ entities of same dimension, or explicit "X and Y" / "X vs Y" targets)
        comparison_targets: tuple[str, ...] = ()
        for col_name in ("districts", "publisher", "aspects", "sentiment_label", "language"):
            if len(entities.get(col_name, [])) >= 2:
                comparison_targets = tuple(entities[col_name][:4])
                break
        if len(comparison_targets) < 2:
            cmp_pair = re.search(
                r"\b(?:compare|between)\b.+?\b([A-Za-z0-9_\u0900-\u097F]+)\s+(?:and|vs|versus|aur|और)\s+([A-Za-z0-9_\u0900-\u097F]+)",
                canonical,
            ) or re.search(
                r"\b([A-Za-z0-9_\u0900-\u097F]+)\s+(?:vs|versus|बनाम)\s+([A-Za-z0-9_\u0900-\u097F]+)",
                canonical,
            )
            if cmp_pair:
                left, right = cmp_pair.group(1).strip(), cmp_pair.group(2).strip()
                if left not in _FOLLOWUP_PRONOUNS and right not in _FOLLOWUP_PRONOUNS and left != right:
                    comparison_targets = (left, right)

        has_agg_cue = any(_contains_phrase(canonical, term) for term in _AGGREGATION_TERMS)
        has_cmp_cue = any(_contains_phrase(canonical, term) for term in _COMPARISON_TERMS)
        has_pronoun = any(tok in _FOLLOWUP_PRONOUNS for tok in norm_result.tokens)

        aggregation: str | None = None
        if has_agg_cue:
            if any(_contains_phrase(canonical, t) for t in ("average", "mean", "ausat", "औसत")):
                aggregation = "avg"
            elif any(_contains_phrase(canonical, t) for t in ("sum",)):
                aggregation = "sum"
            elif any(_contains_phrase(canonical, t) for t in ("breakdown", "distribution")):
                aggregation = "breakdown"
            elif group_by and not any(col in filters for col in (group_by,)):
                # e.g. "How many districts are there?" / "Kitne jile hain?" -> distinct count!
                if re.search(
                    r"\b(how many|kitne|kitni|total)\b.*\b(districts?|jile|jila|publishers?|aspects?|topics?|languages?|tables?)\b",
                    canonical,
                ) or any(w in canonical for w in ("कितने जिले", "जिला कितने", "कितने विषय", "कितने प्रकाशक")):
                    aggregation = "distinct_count"
                else:
                    aggregation = "count"
            else:
                aggregation = "count"

        # Subject & requested info
        subject: str | None = None
        if entities.get("districts"):
            subject = ", ".join(entities["districts"])
        elif entities.get("publisher"):
            subject = ", ".join(entities["publisher"])
        elif entities.get("location"):
            subject = "Uttarakhand"
        elif group_by:
            subject = group_by
        elif entities.get("aspects"):
            subject = ", ".join(entities["aspects"])
        elif search_terms:
            subject = " ".join(search_terms[:3])

        requested_info: list[str] = []
        if unavailable_fields:
            requested_info.extend(unavailable_fields)
        if aggregation:
            requested_info.append(aggregation)
        if ranking:
            requested_info.append(f"top_{ranking['limit']}_{ranking['order']}")
        if group_by:
            requested_info.append(group_by)

        # 3. Intent classification & ambiguity checks
        intent = QueryIntent.EXPLORATORY
        requires_agg = False
        needs_clarification = False
        clarification_question: str | None = None
        confidence = 0.85

        if unavailable_fields and not ranking and not has_cmp_cue:
            intent = QueryIntent.UNAVAILABLE
        elif unavailable_fields and ranking and unavailable_fields[0] == "population":
            # e.g. "Which district has the highest population?" -> unavailable metric
            intent = QueryIntent.UNAVAILABLE
        elif has_cmp_cue or (len(comparison_targets) >= 2 and not has_agg_cue):
            intent = QueryIntent.COMPARISON
            if len(comparison_targets) < 2:
                needs_clarification = True
                clarification_question = (
                    "Which two districts, publishers, or topics would you like me to compare?"
                )
        elif ranking is not None:
            intent = QueryIntent.RANKING
            requires_agg = True
            if not group_by and ranking["metric"] == "article_count" and not entities and not search_terms:
                # e.g. "Show top 5." or "Which is the largest?" without context
                needs_clarification = True
                clarification_question = (
                    "Could you clarify what you want to rank (for example: top districts, top publishers, top topics, or longest articles)?"
                )
        elif has_agg_cue:
            intent = QueryIntent.AGGREGATION
            requires_agg = True
        elif asks_about_sources or asks_technical_details:
            intent = QueryIntent.LOOKUP
            if not subject:
                subject = (
                    "dataset schema and technical details"
                    if asks_technical_details
                    else "data sources"
                )
            confidence = 0.92
        elif any(canonical.startswith(prefix) for prefix in _LOOKUP_PREFIXES) or entities or search_terms:
            if has_pronoun and not entities and not search_terms and not group_by:
                intent = QueryIntent.CLARIFICATION_NEEDED
                needs_clarification = True
                clarification_question = (
                    "Could you clarify which district, publisher, or topic you are referring to?"
                )
            elif len(keywords) <= 1 and not entities and not group_by and not search_terms:
                intent = QueryIntent.CLARIFICATION_NEEDED
                needs_clarification = True
                clarification_question = (
                    "Could you share a bit more detail on what you'd like to know?"
                )
            else:
                intent = QueryIntent.LOOKUP
                if not entities and not group_by and search_terms:
                    confidence = 0.72
        elif not keywords or len(normalized) < 3:
            intent = QueryIntent.CLARIFICATION_NEEDED
            needs_clarification = True
            clarification_question = "Could you enter a more specific question so I can help you accurately?"
        else:
            intent = QueryIntent.EXPLORATORY
            confidence = 0.55

        if needs_clarification:
            intent = QueryIntent.CLARIFICATION_NEEDED

        logger.info(
            "Query processed and classified.",
            extra={
                "event_name": "query_processed",
                "event_details": {
                    "length": len(normalized),
                    "language": language,
                    "intent": intent.value,
                    "keyword_count": len(keywords),
                    "requires_aggregation": requires_agg,
                    "entities": entities,
                    "corrections": norm_result.corrections,
                },
            },
        )
        return ProcessedQuery(
            original_text=raw_query,
            normalized_text=normalized,
            intent=intent,
            keywords=keywords,
            requires_aggregation=requires_agg,
            needs_clarification=needs_clarification,
            language=language,
            canonical_text=canonical,
            subject=subject,
            requested_info=tuple(requested_info),
            entities=entities,
            filters=filters,
            time_range=time_range,
            comparison_targets=comparison_targets,
            aggregation=aggregation,
            group_by=group_by,
            ranking=ranking,
            search_terms=search_terms,
            unavailable_fields=unavailable_fields,
            clarification_question=clarification_question,
            asks_about_sources=asks_about_sources,
            asks_technical_details=asks_technical_details,
            confidence=confidence,
            corrections=norm_result.corrections,
        )
