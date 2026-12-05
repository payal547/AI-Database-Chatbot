"""Comprehensive 49-query evaluation suite for multilingual NLU, context resolution, SQL generation, and retrieval."""

from pathlib import Path
import sqlite3
from typing import Any

import pytest

from app.context.conversation import ConversationContextManager
from app.core.exceptions import RetrievalError
from app.database.sqlite import SQLiteDatabaseConnector
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.query.llm_analyzer import GeminiQueryAnalyzer
from app.query.models import QueryIntent
from app.query.processor import DefaultQueryProcessor
from app.repositories.sqlite import SQLiteDataRepository
from app.retrieval.router import RetrievalStrategyRouter
from app.retrieval.sql_planner import validate_read_only_sql
from app.retrieval.sqlite import SQLiteDataRetriever

UTTARAKHAND_DB = Path(__file__).resolve().parents[1] / "uttarakhand.db"


EVALUATION_CASES: list[dict[str, Any]] = [
    # --- English (12) ---
    {
        "id": "en_01", "category": "english", "session": "s_en_1",
        "query": "How many articles are in the database?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=3312"],
    },
    {
        "id": "en_02", "category": "english", "session": "s_en_2",
        "query": "How many districts are there?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "en_03", "category": "english", "session": "s_en_3",
        "query": "Show the top 5 districts by article count.",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["1. Champawat: 1848", "2. Dehradun: 788", "5. Chamoli: 248"],
    },
    {
        "id": "en_04", "category": "english", "session": "s_en_4",
        "query": "Which publisher has the most articles?",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "publisher",
        "expect_sql": True,
        "expect_substrings": ["1. Hindustan: 965"],
    },
    {
        "id": "en_05", "category": "english", "session": "s_en_5",
        "query": "Compare Dehradun and Nainital.",
        "expected_intent": QueryIntent.COMPARISON,
        "expected_entities": {"districts": ["Dehradun", "Nainital"]},
        "expect_sql": True,
        "expect_substrings": ["Dehradun: total_articles=788", "Nainital: total_articles=444"],
    },
    {
        "id": "en_06", "category": "english", "session": "s_en_6",
        "query": "Give me complete information about Champawat.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"districts": ["Champawat"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=1848", "Champawat"],
    },
    {
        "id": "en_07", "category": "english", "session": "s_en_7",
        "query": "How many negative English articles mention Dehradun?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"sentiment_label": ["negative"], "language": ["en"], "districts": ["Dehradun"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows="],
    },
    {
        "id": "en_08", "category": "english", "session": "s_en_8",
        "query": "What is the average word count and sentiment score across all articles?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expect_sql": True,
        "expect_substrings": ["avg=306.3753", "avg=-0.0753"],
    },
    {
        "id": "en_09", "category": "english", "session": "s_en_9",
        "query": "Find news about exam paper leak.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"aspects": ["exam_paper_leak"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=113"],
    },
    {
        "id": "en_10", "category": "english", "session": "s_en_10",
        "query": "Show articles published in October 2026 about infrastructure.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"aspects": ["infrastructure"]},
        "expect_sql": True,
        "expect_substrings": ["2026-10"],
    },
    {
        "id": "en_11", "category": "english", "session": "s_en_11",
        "query": "Compare Hindustan and Amar Ujala.",
        "expected_intent": QueryIntent.COMPARISON,
        "expected_entities": {"publisher": ["Hindustan", "Amar Ujala"]},
        "expect_sql": True,
        "expect_substrings": ["Hindustan: total_articles=965", "Amar Ujala: total_articles="],
    },
    {
        "id": "en_12", "category": "english", "session": "s_en_12",
        "query": "Which district has the lowest number of articles?",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["1. Pauri Garhwal: 149"],
    },
    # --- Hindi (6) ---
    {
        "id": "hi_01", "category": "hindi", "session": "s_hi_1",
        "query": "डेटाबेस में कुल कितने लेख हैं?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=3312"],
    },
    {
        "id": "hi_02", "category": "hindi", "session": "s_hi_2",
        "query": "उत्तराखंड में कितने जिले हैं?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "hi_03", "category": "hindi", "session": "s_hi_3",
        "query": "चमोली में हुए हादसों या आपदा की खबरें दिखाओ।",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"districts": ["Chamoli"], "aspects": ["environment_disaster"]},
        "expect_sql": True,
        "expect_substrings": ["Chamoli"],
    },
    {
        "id": "hi_04", "category": "hindi", "session": "s_hi_4",
        "query": "सबसे ज्यादा खबरें किस जिले की हैं?",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["1. Champawat: 1848"],
    },
    {
        "id": "hi_05", "category": "hindi", "session": "s_hi_5",
        "query": "देहरादून और नैनीताल की तुलना करो।",
        "expected_intent": QueryIntent.COMPARISON,
        "expected_entities": {"districts": ["Dehradun", "Nainital"]},
        "expect_sql": True,
        "expect_substrings": ["Dehradun: total_articles=788", "Nainital: total_articles=444"],
    },
    {
        "id": "hi_06", "category": "hindi", "session": "s_hi_6",
        "query": "सकारात्मक खबरें कितनी हैं?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"sentiment_label": ["positive"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=533"],
    },
    # --- Hinglish (6) ---
    {
        "id": "hl_01", "category": "hinglish", "session": "s_hl_1",
        "query": "Kitne district hain?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "hl_02", "category": "hinglish", "session": "s_hl_2",
        "query": "Total jile kitne hai?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "hl_03", "category": "hinglish", "session": "s_hl_3",
        "query": "How many jila are there?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "hl_04", "category": "hinglish", "session": "s_hl_4",
        "query": "UK ke districts batao.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expected_group_by": "districts",
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13", "Champawat", "Pauri Garhwal"],
    },
    {
        "id": "hl_05", "category": "hinglish", "session": "s_hl_5",
        "query": "Sabse jyada news kis publisher ne publish ki hai?",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "publisher",
        "expect_sql": True,
        "expect_substrings": ["1. Hindustan: 965"],
    },
    {
        "id": "hl_06", "category": "hinglish", "session": "s_hl_6",
        "query": "Dehradun me negative news kitni hai?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"districts": ["Dehradun"], "sentiment_label": ["negative"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=307"],
    },
    # --- Synonyms & Abbreviations (5) ---
    {
        "id": "syn_01", "category": "synonym", "session": "s_syn_1",
        "query": "Count total stories in Eng.",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"language": ["en"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=283"],
    },
    {
        "id": "syn_02", "category": "synonym", "session": "s_syn_2",
        "query": "Show protest and agitation coverage in US Nagar.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"aspects": ["protest_agitation"], "districts": ["Udham Singh Nagar"]},
        "expect_sql": True,
        "expect_substrings": ["Udham Singh Nagar"],
    },
    {
        "id": "syn_03", "category": "synonym", "session": "s_syn_3",
        "query": "What is the breakdown of sentiments (pos, neg, neutral)?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"sentiment_label": ["positive", "negative", "neutral"]},
        "expected_group_by": "sentiment_label",
        "expect_sql": True,
        "expect_substrings": ["neutral: 1772", "negative: 1007", "positive: 533"],
    },
    {
        "id": "syn_04", "category": "synonym", "session": "s_syn_4",
        "query": "Tell me about tourism and pilgrimage news in Tehri.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"aspects": ["tourism_religion"], "districts": ["Tehri Garhwal"]},
        "expect_sql": True,
        "expect_substrings": ["Tehri Garhwal"],
    },
    {
        "id": "syn_05", "category": "synonym", "session": "s_syn_5",
        "query": "Show recruitment and bharti news in UK.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"aspects": ["recruitment_jobs"], "location": ["Uttarakhand"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=187"],
    },
    # --- Spelling Mistakes & Informal (5) ---
    {
        "id": "typ_01", "category": "typo", "session": "s_typ_1",
        "query": "How many artcles are frm Dehradoon?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"districts": ["Dehradun"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=788"],
    },
    {
        "id": "typ_02", "category": "typo", "session": "s_typ_2",
        "query": "Top 3 pubishers in Nainitaal",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {"districts": ["Nainital"]},
        "expected_group_by": "publisher",
        "expect_sql": True,
        "expect_substrings": ["Ranking top 3"],
    },
    {
        "id": "typ_03", "category": "typo", "session": "s_typ_3",
        "query": "Negtive news in Chmapawat",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"sentiment_label": ["negative"], "districts": ["Champawat"]},
        "expect_sql": True,
        "expect_substrings": ["Champawat"],
    },
    {
        "id": "typ_04", "category": "typo", "session": "s_typ_4",
        "query": "Compair Haridwar nd Almora",
        "expected_intent": QueryIntent.COMPARISON,
        "expected_entities": {"districts": ["Haridwar", "Almora"]},
        "expect_sql": True,
        "expect_substrings": ["Haridwar: total_articles=223", "Almora: total_articles=150"],
    },
    {
        "id": "typ_05", "category": "typo", "session": "s_typ_5",
        "query": "Sentimnt score avg kya h",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {},
        "expect_sql": True,
        "expect_substrings": ["avg=-0.0753"],
    },
    # --- Context-Aware Multi-Turn Sequence A (4) ---
    {
        "id": "fu_a1", "category": "followup", "session": "seq_a",
        "query": "Tell me about Uttarakhand.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=3312"],
    },
    {
        "id": "fu_a2", "category": "followup", "session": "seq_a",
        "query": "How many districts does it have?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expected_group_by": "districts",
        "expect_resolved": True,
        "expect_sql": True,
        "expect_substrings": ["total_distinct=13"],
    },
    {
        "id": "fu_a3", "category": "followup", "session": "seq_a",
        "query": "Which is the largest?",
        "expected_intent": QueryIntent.RANKING,
        "expected_entities": {},
        "expected_group_by": "districts",
        "expect_resolved": True,
        "expect_sql": True,
        "expect_substrings": ["1. Champawat: 1848"],
    },
    {
        "id": "fu_a4", "category": "followup", "session": "seq_a",
        "query": "What about its population?",
        "expected_intent": QueryIntent.UNAVAILABLE,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expect_resolved": True,
        "expect_sql": False,
        "expect_substrings": ["NOT available", "population"],
    },
    # --- Context-Aware Multi-Turn Sequence B (3) ---
    {
        "id": "fu_b1", "category": "followup", "session": "seq_b",
        "query": "Tell me about Dehradun news.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {"districts": ["Dehradun"]},
        "expect_sql": True,
        "expect_substrings": ["matched_rows=788"],
    },
    {
        "id": "fu_b2", "category": "followup", "session": "seq_b",
        "query": "How many of those are negative?",
        "expected_intent": QueryIntent.AGGREGATION,
        "expected_entities": {"districts": ["Dehradun"], "sentiment_label": ["negative"]},
        "expect_resolved": True,
        "expect_sql": True,
        "expect_substrings": ["matched_rows=307"],
    },
    {
        "id": "fu_b3", "category": "followup", "session": "seq_b",
        "query": "Compare it with Nainital.",
        "expected_intent": QueryIntent.COMPARISON,
        "expected_entities": {"districts": ["Dehradun", "Nainital"]},
        "expect_resolved": True,
        "expect_sql": True,
        "expect_substrings": ["Dehradun: total_articles=788", "Nainital: total_articles=444"],
    },
    # --- Ambiguous / Incomplete (4) ---
    {
        "id": "amb_01", "category": "ambiguous", "session": "s_amb_1",
        "query": "Which is the largest?",
        "expected_intent": QueryIntent.CLARIFICATION_NEEDED,
        "expected_entities": {},
        "expect_clarification": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    {
        "id": "amb_02", "category": "ambiguous", "session": "s_amb_2",
        "query": "Show top 5.",
        "expected_intent": QueryIntent.CLARIFICATION_NEEDED,
        "expected_entities": {},
        "expect_clarification": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    {
        "id": "amb_03", "category": "ambiguous", "session": "s_amb_3",
        "query": "Compare them.",
        "expected_intent": QueryIntent.CLARIFICATION_NEEDED,
        "expected_entities": {},
        "expect_clarification": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    {
        "id": "amb_04", "category": "ambiguous", "session": "s_amb_4",
        "query": "Tell me about it.",
        "expected_intent": QueryIntent.CLARIFICATION_NEEDED,
        "expected_entities": {},
        "expect_clarification": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    # --- Unavailable Information (4) ---
    {
        "id": "unv_01", "category": "unavailable", "session": "s_unv_1",
        "query": "Which district has the highest population?",
        "expected_intent": QueryIntent.UNAVAILABLE,
        "expected_entities": {},
        "expect_sql": False,
        "expect_substrings": ["NOT available", "population"],
    },
    {
        "id": "unv_02", "category": "unavailable", "session": "s_unv_2",
        "query": "Uttarakhand me sabse jyada population kaha hai?",
        "expected_intent": QueryIntent.UNAVAILABLE,
        "expected_entities": {"location": ["Uttarakhand"]},
        "expect_sql": False,
        "expect_substrings": ["NOT available", "population"],
    },
    {
        "id": "unv_03", "category": "unavailable", "session": "s_unv_3",
        "query": "What is the GDP and literacy rate of Champawat?",
        "expected_intent": QueryIntent.UNAVAILABLE,
        "expected_entities": {"districts": ["Champawat"]},
        "expect_sql": True,
        "expect_substrings": ["NOT available", "gdp", "literacy_rate"],
    },
    {
        "id": "unv_04", "category": "unavailable", "session": "s_unv_4",
        "query": "Show stock market prices of Tata Motors in 2025.",
        "expected_intent": QueryIntent.UNAVAILABLE,
        "expected_entities": {},
        "expect_sql": False,
        "expect_substrings": ["NOT available", "stock_price"],
    },
    {
        "id": "unv_05", "category": "unavailable", "session": "s_unv_5",
        "query": "Tell me about Martian spaceports on Pluto.",
        "expected_intent": QueryIntent.LOOKUP,
        "expected_entities": {},
        "expect_sql": False,
        "expect_zero_records": True,
        "expect_substrings": [],
    },
    # --- Conversational Fast-Path (3) ---
    {
        "id": "conv_01", "category": "conversational", "session": "s_conv_1",
        "query": "Hello!",
        "expected_intent": QueryIntent.CONVERSATIONAL,
        "expected_entities": {},
        "expect_conversational": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    {
        "id": "conv_02", "category": "conversational", "session": "s_conv_2",
        "query": "Namaste, how can you help me?",
        "expected_intent": QueryIntent.CONVERSATIONAL,
        "expected_entities": {},
        "expect_conversational": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
    {
        "id": "conv_03", "category": "conversational", "session": "s_conv_3",
        "query": "Thank you!",
        "expected_intent": QueryIntent.CONVERSATIONAL,
        "expected_entities": {},
        "expect_conversational": True,
        "expect_sql": False,
        "expect_substrings": [],
    },
]


@pytest.mark.skipif(not UTTARAKHAND_DB.is_file(), reason="uttarakhand.db not present")
@pytest.mark.anyio
async def test_49_query_understanding_and_retrieval_evaluation() -> None:
    assert len(EVALUATION_CASES) >= 40

    connector = SQLiteDatabaseConnector(f"sqlite:///{UTTARAKHAND_DB.as_posix()}")
    connector.connect()
    try:
        catalog = connector.get_schema_catalog()
        assert catalog is not None
        processor = DefaultQueryProcessor(schema_catalog=catalog)
        ctx_manager = ConversationContextManager()
        repo = SQLiteDataRepository(connector)
        retriever = SQLiteDataRetriever(connector, repo)
        router = RetrievalStrategyRouter()

        failures: list[str] = []

        for case in EVALUATION_CASES:
            cid = case["id"]
            pq = processor.process(case["query"])
            pq = ctx_manager.resolve(case["session"], pq)

            if pq.intent != case["expected_intent"]:
                failures.append(f"{cid}: expected intent {case['expected_intent']}, got {pq.intent}")

            for col, exp_vals in case["expected_entities"].items():
                got_vals = pq.entities.get(col, [])
                if not all(v in got_vals for v in exp_vals):
                    failures.append(f"{cid}: expected entities[{col}]={exp_vals}, got {got_vals}")

            if "expected_group_by" in case and pq.group_by != case["expected_group_by"]:
                failures.append(f"{cid}: expected group_by={case['expected_group_by']}, got {pq.group_by}")

            if case.get("expect_resolved") and not pq.resolved_from_context:
                failures.append(f"{cid}: expected resolved_from_context=True")

            if case.get("expect_conversational"):
                assert pq.is_conversational and pq.conversational_reply
                ctx_manager.record_turn(case["session"], pq, pq.conversational_reply, status="conversational")
                continue

            if case.get("expect_clarification"):
                assert pq.needs_clarification and pq.clarification_question
                ctx_manager.record_turn(case["session"], pq, pq.clarification_question, status="clarification_needed")
                continue

            plan = router.select_plan(connector, pq)
            records = await retriever.retrieve(pq, plan)
            combined = "\n".join(rec.content for rec in records)

            if case.get("expect_zero_records"):
                if records:
                    failures.append(f"{cid}: expected 0 records, got {len(records)}")
            else:
                if not records:
                    failures.append(f"{cid}: expected retrieved records, got 0")

            if case.get("expect_sql"):
                sqls = [
                    q
                    for rec in records
                    for q in rec.metadata.get("sql_queries", [])
                ]
                if not sqls:
                    failures.append(f"{cid}: expected validated SQL queries in metadata")
                for sql in sqls:
                    validate_read_only_sql(sql, catalog.all_table_names())

            for expected_sub in case.get("expect_substrings", []):
                if expected_sub.lower() not in combined.lower():
                    failures.append(f"{cid}: missing '{expected_sub}' in retrieved context: {combined[:300]}")

            ctx_manager.record_turn(case["session"], pq, combined[:300], status="answered")

        assert not failures, "Evaluation failures:\n" + "\n".join(failures)
    finally:
        connector.disconnect()


def test_sql_safety_validator_blocks_mutating_and_invalid_sql() -> None:
    allowed = {"articles"}
    validate_read_only_sql('SELECT COUNT(*) FROM "articles"', allowed)

    dangerous = [
        "DELETE FROM articles",
        "DROP TABLE articles",
        "UPDATE articles SET title='x'",
        "INSERT INTO articles VALUES ('1')",
        "ALTER TABLE articles ADD COLUMN x TEXT",
        "SELECT * FROM articles; DROP TABLE articles",
        "SELECT * FROM articles -- comment",
        "SELECT * FROM nonexistent_table",
        "PRAGMA writable_schema=ON",
    ]
    for sql in dangerous:
        with pytest.raises(RetrievalError):
            validate_read_only_sql(sql, allowed)


@pytest.mark.anyio
async def test_gemini_query_analyzer_validates_against_schema_catalog() -> None:
    class MockNLUProvider(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "mock"

        @property
        def model_name(self) -> str:
            return "mock"

        def is_configured(self) -> bool:
            return True

        async def generate(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                text=(
                    '{"intent": "aggregation", "subject": "Dehradun", '
                    '"filters": {"districts": ["Dehradun"], "fake_col": ["bad"]}, '
                    '"group_by": "districts", "ranking_order": null, "ranking_limit": null, '
                    '"comparison_targets": [], "search_terms": ["rain"], '
                    '"unavailable_concepts": ["population"], '
                    '"needs_clarification": false, "clarification_question": null}'
                ),
                model="mock",
                provider="mock",
            )

        async def count_tokens(self, text: str) -> int:
            return len(text)

    if not UTTARAKHAND_DB.is_file():
        pytest.skip("uttarakhand.db not present")

    connector = SQLiteDatabaseConnector(f"sqlite:///{UTTARAKHAND_DB.as_posix()}")
    connector.connect()
    try:
        catalog = connector.get_schema_catalog()
        processor = DefaultQueryProcessor(schema_catalog=catalog)
        pq = processor.process("Tell me something interesting about local happenings")
        analyzer = GeminiQueryAnalyzer(MockNLUProvider())
        enriched = await analyzer.enrich(pq, catalog=catalog, history=[])
        assert enriched.understanding_source == "hybrid_gemini"
        assert "districts" in enriched.filters
        assert "fake_col" not in enriched.filters
    finally:
        connector.disconnect()
