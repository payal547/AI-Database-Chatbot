"""Session-scoped conversation context store and follow-up reference resolver."""

from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
import re
import threading
from typing import Any

from app.query.models import ProcessedQuery, QueryIntent

_PRONOUN_RE = re.compile(
    r"(?<![a-z0-9_])(it|its|this|they|them|those|that|there|these|"
    r"ye|yeh|yah|iska|iski|iske|uska|uski|uske|unka|unki|unme|usme|waha|wahan|"
    r"यह|ये|इस|इसका|इसकी|इसके|उसका|उसकी|उसके|उनमें|उसमें|वहां)(?![a-z0-9_])",
    re.IGNORECASE,
)
_SWAP_FOLLOWUP_RE = re.compile(
    r"^\s*(?:what\s+about|how\s+about|and\s+for|and\s+in|and)\b",
    re.IGNORECASE,
)
_FILTER_REFINEMENT_RE = re.compile(
    r"^\s*(?:only|just|sirf|keval|in\s+(?:hindi|english)|sirf\s+(?:hindi|english))\b",
    re.IGNORECASE,
)
_ELABORATION_FOLLOWUP_RE = re.compile(
    r"^\s*(?:tell\s+me\s+more|more\s+details|explain\s+(?:more|further)|elaborate|"
    r"aur\s+(?:batao|bataiye|details?)|विस्तार\s+से|और\s+(?:बताएं|बताइए|बताओ))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConversationTurn:
    """Immutable snapshot of a single user/assistant conversation exchange."""

    user_message: str
    assistant_answer: str
    intent: QueryIntent
    subject: str | None = None
    entities: dict[str, list[str]] = field(default_factory=dict)
    filters: dict[str, Any] = field(default_factory=dict)
    group_by: str | None = None
    ranking: dict[str, Any] | None = None
    comparison_targets: tuple[str, ...] = ()
    status: str = "answered"


@dataclass
class ConversationSession:
    """Mutable per-session state holding recent turns and active discourse entities."""

    session_id: str
    turns: deque[ConversationTurn] = field(default_factory=lambda: deque(maxlen=10))
    active_subject: str | None = None
    active_entities: dict[str, list[str]] = field(default_factory=dict)
    active_filters: dict[str, Any] = field(default_factory=dict)
    active_group_by: str | None = None
    active_intent: QueryIntent | None = None
    active_ranking: dict[str, Any] | None = None
    last_comparison_targets: tuple[str, ...] = ()


class ConversationContextManager:
    """Thread-safe bounded conversation store resolving follow-up references."""

    def __init__(self, max_sessions: int = 500) -> None:
        self._max_sessions = max(10, max_sessions)
        self._sessions: OrderedDict[str, ConversationSession] = OrderedDict()
        self._lock = threading.RLock()

    def _get_or_create_session(self, session_id: str) -> ConversationSession:
        session = self._sessions.get(session_id)
        if session is not None:
            self._sessions.move_to_end(session_id)
            return session
        session = ConversationSession(session_id=session_id)
        self._sessions[session_id] = session
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return session

    def get_history_summary(self, session_id: str | None, max_turns: int = 3) -> list[dict[str, Any]]:
        """Return recent turns for hybrid NLU disambiguation without exposing raw DB rows."""
        if not session_id:
            return []
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or not session.turns:
                return []
            recent = list(session.turns)[-max_turns:]
            return [
                {
                    "user": turn.user_message,
                    "assistant_preview": turn.assistant_answer[:220],
                    "intent": turn.intent.value,
                    "subject": turn.subject,
                    "entities": turn.entities,
                    "group_by": turn.group_by,
                }
                for turn in recent
            ]

    def clear_session(self, session_id: str) -> None:
        """Delete a single conversation session."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def resolve(self, session_id: str | None, query: ProcessedQuery) -> ProcessedQuery:
        """Resolve anaphoric, implicit-metric, and filter-refinement follow-ups using session state."""
        if not session_id or query.is_conversational:
            return query

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or not session.turns:
                return query

            text = query.canonical_text or query.normalized_text.lower()
            has_pronoun = bool(_PRONOUN_RE.search(text))
            is_swap_followup = bool(_SWAP_FOLLOWUP_RE.search(text))
            is_filter_refine = bool(_FILTER_REFINEMENT_RE.search(text))
            is_elaboration = bool(_ELABORATION_FOLLOWUP_RE.search(text))

            merged_entities = {k: list(v) for k, v in query.entities.items()}
            merged_filters = {k: (list(v) if isinstance(v, list) else v) for k, v in query.filters.items()}
            new_intent = query.intent
            new_subject = query.subject
            new_group_by = query.group_by
            new_ranking = dict(query.ranking) if query.ranking else None
            new_requires_agg = query.requires_aggregation
            new_needs_clarification = query.needs_clarification
            new_clarification = query.clarification_question
            new_comparison = query.comparison_targets
            resolved = False

            # Case 1: Ambiguous pronoun immediately following a 2-entity comparison
            # e.g., after "Compare Dehradun and Nainital", user says "Tell me more about it"
            if (
                has_pronoun
                and len(session.last_comparison_targets) >= 2
                and not merged_entities
                and new_intent != QueryIntent.UNAVAILABLE
                and not query.group_by
                and new_ranking is None
                and not query.asks_about_sources
                and not query.asks_technical_details
            ):
                opts = " or ".join(session.last_comparison_targets[:2])
                return replace(
                    query,
                    intent=QueryIntent.CLARIFICATION_NEEDED,
                    needs_clarification=True,
                    clarification_question=f"Could you clarify whether you are asking about {opts}?",
                    resolved_from_context=True,
                )

            # Case 2: Comparison follow-up ("Compare it with Nainital" / "Compare with Amar Ujala")
            if query.intent in {QueryIntent.COMPARISON, QueryIntent.CLARIFICATION_NEEDED} and (
                "compare" in text or "vs" in text or "versus" in text or "tulna" in text or "तुलना" in text
            ):
                if len(new_comparison) < 2:
                    for col_name in ("districts", "publisher", "aspects", "sentiment_label", "language"):
                        curr_vals = merged_entities.get(col_name, [])
                        prev_vals = session.active_entities.get(col_name, [])
                        if len(curr_vals) == 1 and prev_vals:
                            combined = []
                            for v in [*prev_vals, *curr_vals]:
                                if v not in combined:
                                    combined.append(v)
                            if len(combined) >= 2:
                                merged_entities[col_name] = combined
                                merged_filters[col_name] = combined
                                new_comparison = tuple(combined[:4])
                                new_intent = QueryIntent.COMPARISON
                                new_needs_clarification = False
                                new_clarification = None
                                new_subject = " vs ".join(combined[:2])
                                resolved = True
                                break

            # Case 3: Implicit ranking follow-up ("Which is the largest?" / "Show top 5" after districts)
            if (
                new_ranking is not None
                and not new_group_by
                and session.active_group_by
            ):
                new_group_by = session.active_group_by
                new_ranking["target"] = session.active_group_by
                new_intent = QueryIntent.RANKING
                new_requires_agg = True
                new_needs_clarification = False
                new_clarification = None
                if session.active_subject:
                    new_subject = f"{session.active_subject} {session.active_group_by}".strip()
                resolved = True

            # Case 4: Pronoun or elaboration follow-up ("How many districts does it have?",
            # "Tell me more", "What are your sources for this?")
            if has_pronoun or (is_elaboration and not merged_entities):
                for col_name, vals in session.active_entities.items():
                    if col_name not in merged_entities and vals:
                        # Avoid pulling unrelated district if user is asking about a different specific publisher, etc.
                        if col_name == "location" or not any(
                            c in merged_entities for c in ("districts", "publisher")
                        ):
                            merged_entities[col_name] = list(vals)
                            if col_name != "location":
                                merged_filters[col_name] = list(vals)
                            resolved = True

                if not new_subject and session.active_subject:
                    new_subject = session.active_subject
                    resolved = True
                elif new_subject == query.group_by and session.active_subject:
                    new_subject = session.active_subject
                    resolved = True

                if query.unavailable_fields and session.active_subject:
                    new_subject = session.active_subject
                    resolved = True

                if new_needs_clarification and (merged_entities or new_group_by or new_subject):
                    new_needs_clarification = False
                    new_clarification = None
                    new_intent = QueryIntent.AGGREGATION if new_requires_agg else QueryIntent.LOOKUP
                    resolved = True

            # Case 5: Entity swap follow-up ("What about Nainital?", "And for Chamoli?")
            if is_swap_followup and merged_entities and not query.unavailable_fields:
                for col_name, vals in session.active_filters.items():
                    if col_name not in merged_filters:
                        merged_filters[col_name] = list(vals) if isinstance(vals, list) else vals
                        if isinstance(vals, list) and col_name not in merged_entities:
                            merged_entities[col_name] = list(vals)
                if session.active_intent in {QueryIntent.AGGREGATION, QueryIntent.RANKING} and new_intent == QueryIntent.LOOKUP:
                    new_intent = session.active_intent
                    new_requires_agg = session.active_intent in {QueryIntent.AGGREGATION, QueryIntent.RANKING}
                    if not new_group_by and session.active_group_by:
                        new_group_by = session.active_group_by
                    if not new_ranking and session.active_ranking:
                        new_ranking = dict(session.active_ranking)
                resolved = True

            # Case 6: Filter refinement follow-up ("Only negative", "Only English")
            if is_filter_refine and merged_filters:
                for col_name, vals in session.active_entities.items():
                    if col_name not in merged_entities:
                        merged_entities[col_name] = list(vals)
                        if col_name != "location":
                            merged_filters[col_name] = list(vals)
                if session.active_group_by and not new_group_by:
                    new_group_by = session.active_group_by
                if session.active_intent in {QueryIntent.AGGREGATION, QueryIntent.RANKING}:
                    new_intent = session.active_intent
                    new_requires_agg = True
                if session.active_ranking and not new_ranking:
                    new_ranking = dict(session.active_ranking)
                new_needs_clarification = False
                new_clarification = None
                resolved = True

            if not resolved:
                return query

            return replace(
                query,
                intent=new_intent,
                subject=new_subject,
                entities=merged_entities,
                filters=merged_filters,
                group_by=new_group_by,
                ranking=new_ranking,
                requires_aggregation=new_requires_agg,
                needs_clarification=new_needs_clarification,
                clarification_question=new_clarification,
                comparison_targets=new_comparison,
                resolved_from_context=True,
            )

    def record_turn(
        self,
        session_id: str | None,
        query: ProcessedQuery,
        assistant_answer: str,
        *,
        status: str = "answered",
    ) -> None:
        """Persist turn state for subsequent context-aware follow-up resolution."""
        if not session_id:
            return

        with self._lock:
            session = self._get_or_create_session(session_id)
            turn = ConversationTurn(
                user_message=query.normalized_text,
                assistant_answer=assistant_answer[:500],
                intent=query.intent,
                subject=query.subject,
                entities={k: list(v) for k, v in query.entities.items()},
                filters={k: (list(v) if isinstance(v, list) else v) for k, v in query.filters.items()},
                group_by=query.group_by,
                ranking=dict(query.ranking) if query.ranking else None,
                comparison_targets=query.comparison_targets,
                status=status,
            )
            session.turns.append(turn)

            if query.is_conversational or query.needs_clarification:
                return

            if query.subject:
                session.active_subject = query.subject
            if query.entities:
                # Preserve location context unless replaced by a specific district/publisher focus
                new_active_entities = dict(session.active_entities)
                for col, vals in query.entities.items():
                    if vals:
                        new_active_entities[col] = list(vals)
                session.active_entities = new_active_entities
            if query.filters:
                session.active_filters = {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in query.filters.items()
                }
            if query.group_by:
                session.active_group_by = query.group_by
            elif query.intent not in {QueryIntent.UNAVAILABLE}:
                # Clear stale group_by only when switching to a specific row lookup
                if query.intent == QueryIntent.LOOKUP and query.search_terms:
                    session.active_group_by = None

            session.active_intent = query.intent
            session.active_ranking = dict(query.ranking) if query.ranking else None
            if len(query.comparison_targets) >= 2:
                session.last_comparison_targets = query.comparison_targets
            elif query.entities.get("districts") and len(query.entities["districts"]) == 1:
                session.last_comparison_targets = ()
