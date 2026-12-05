# AI Database Chatbot — Project & Architecture Guide

This document describes the complete project from initial setup and phase evolution to its runtime architecture, module responsibilities, database design, security controls, and end-to-end execution flow.

---

## 1. Project Overview & Evolution

**AI Database Chatbot** is a modular, read-only natural-language database assistant built with **Python**, **FastAPI**, **Uvicorn**, **SQLite (`sqlite3`)**, **Google Gemini (`google-genai`)**, and a static **HTML / CSS / JavaScript** frontend.

### Development Progression

1. **Phase 1 — Hardened Core Infrastructure (Initial Scaffold)**
   - Built configuration management (`app/core/config.py`), structured rotating JSON logging with request correlation and secret masking (`app/core/logging.py`, `app/core/security.py`), centralized exception mapping (`app/core/exceptions.py`, `app/api/exception_handlers.py`), ASGI middleware (`app/api/middleware.py`), query screening (`app/query/`), context budgeting (`app/context/`), Gemini LLM abstraction (`app/llm/`), response citation validation (`app/validation/`), and the frontend UI (`frontend/`).
   - Database access was intentionally decoupled behind abstract interfaces (`DatabaseConnector`, `DataRepository`, `DataRetriever`) using unconfigured `Placeholder*` implementations that reported honest readiness states (`database_connected: false`, `chatbot_ready: false`) and returned `503 Service Unavailable` until a real database was attached.

2. **Phase 2 — Read-Only SQLite Integration (`uttarakhand.db`)**
   - Connected the pipeline read-only to the local dataset `uttarakhand.db` (`3,312` news articles in the `articles` table).
   - Implemented `SQLiteDatabaseConnector`, `SQLiteDataRepository`, and `SQLiteDataRetriever`, wired dynamically via `DATABASE_TYPE=sqlite` and `DATABASE_URI` in `app/api/dependencies.py`, and connected cleanly during FastAPI lifespan startup in `app/main.py`.

3. **LAN / Wi-Fi Development Server Access**
   - Configured Uvicorn binding to `0.0.0.0:8000`, added automatic active LAN IPv4 detection (`app/core/network.py`), added dynamic LAN CORS support, and printed both `Local URL` and `Network URL` in the terminal at startup.

---

## 2. Project Directory Structure

```text
AI_Database_Chatbot/
├── .env                                 # Local secrets & runtime settings (gitignored)
├── .env.example                         # Empty environment configuration template
├── .gitignore                           # Excludes .venv, .env, logs/, caches
├── pytest.ini                           # Pytest discovery and options
├── README.md                            # Setup, run, and test quickstart
├── PROJECT_ARCHITECTURE.md              # Full architecture and system flow (this file)
├── requirements.txt                     # Runtime dependencies (FastAPI, Uvicorn, dotenv, google-genai)
├── requirements-dev.txt                 # Runtime + test dependencies (pytest, httpx)
├── uttarakhand.db                       # Existing read-only SQLite 3 database (articles table)
├── logs/
│   ├── app.log                          # Structured JSON rotating info/warning logs
│   └── error.log                        # Structured JSON rotating error logs
├── frontend/
│   ├── index.html                       # Single-page chat UI + 4 status pills
│   ├── styles.css                       # Dark responsive styling
│   └── app.js                           # /api/health polling & /api/chat submission
├── app/
│   ├── __init__.py
│   ├── main.py                          # FastAPI factory, lifespan, CORS, middleware, run_server()
│   ├── api/
│   │   ├── dependencies.py              # AppContainer composition root & adapter selection
│   │   ├── exception_handlers.py        # Domain/HTTP/unhandled exception -> sanitized JSON
│   │   ├── middleware.py                # RequestContextMiddleware (X-Request-ID, rate limit, headers)
│   │   ├── schemas.py                   # Pydantic API request/response models
│   │   └── routes/
│   │       ├── health.py                # GET /api/health
│   │       └── chat.py                  # POST /api/chat
│   ├── core/
│   │   ├── config.py                    # Settings loading, validation, SecretStr wrapping
│   │   ├── exceptions.py                # AppError exception hierarchy & HTTP status codes
│   │   ├── logging.py                   # StructuredJsonFormatter, RequestIdFilter, SecretMaskingFilter
│   │   ├── network.py                   # LAN IPv4 auto-detection & startup URL banner
│   │   └── security.py                  # mask_secrets, sanitize_user_input, prompt-injection & rate limit
│   ├── database/
│   │   ├── models.py                    # DatabaseStatus, DatabaseCapabilities, SourceMetadata
│   │   ├── connector.py                 # DatabaseConnector ABC + PlaceholderDatabaseConnector
│   │   ├── sqlite.py                    # SQLiteDatabaseConnector (read-only ?mode=ro + query_only)
│   │   └── retriever.py                 # Compatibility re-exports to app.retrieval
│   ├── repositories/
│   │   ├── base.py                      # DataRepository ABC + PlaceholderDataRepository
│   │   └── sqlite.py                    # SQLiteDataRepository (schema, SQL aggregates, row search)
│   ├── retrieval/
│   │   ├── models.py                    # RetrievalStrategy, RetrievalPlan, RetrievedRecord
│   │   ├── router.py                    # Capability-based RetrievalStrategyRouter
│   │   ├── retriever.py                 # DataRetriever ABC + PlaceholderDataRetriever
│   │   └── sqlite.py                    # SQLiteDataRetriever
│   ├── query/
│   │   ├── models.py                    # QueryIntent, ProcessedQuery
│   │   └── processor.py                 # DefaultQueryProcessor (validation, hygiene, intent)
│   ├── context/
│   │   └── manager.py                   # DefaultContextManager (dedup, char budget, source tagging)
│   ├── llm/
│   │   ├── base.py                      # LLMProvider ABC, LLMRequest, LLMResponse
│   │   ├── prompts.py                   # Grounded, injection-resistant prompt templates (v1.0.0)
│   │   ├── gemini_provider.py           # GeminiProvider (timeouts, retries, backoff, masking)
│   │   └── gemini_client.py             # Compatibility GeminiClient wrapper
│   ├── validation/
│   │   └── response_validator.py        # GroundedResponseValidator (citations, abstention, masking)
│   ├── orchestration/
│   │   └── chat_service.py              # ChatService 7-stage pipeline coordinator
│   └── rag/
│       └── pipeline.py                  # Compatibility aliases to ChatService
└── tests/
    ├── conftest.py                      # Isolated env & tmp log dir fixture
    ├── test_core_config.py
    ├── test_core_exceptions.py
    ├── test_core_logging_security.py
    ├── test_gemini_provider.py
    ├── test_network_and_startup.py
    ├── test_orchestration_and_api.py
    ├── test_query_context_validation_db.py
    ├── test_security_audit.py
    └── test_sqlite_adapter.py
```

---

## 3. High-Level System Architecture

The backend follows a strict **layered, interface-driven architecture** wired together in the composition root (`app/api/dependencies.py`). High-level orchestration (`ChatService`) depends only on abstract base classes, keeping SQLite and Google Gemini isolated behind adapter boundaries.

```mermaid
flowchart TD
    User["User Browser (Local or Wi-Fi LAN)"] -->|"HTTP GET / or /api/health or POST /api/chat"| Middleware["ASGI Middleware (RequestContextMiddleware + CORSMiddleware)"]
    Middleware --> Routes["FastAPI Routes (/api/health, /api/chat, /health, /)"]
    Routes --> Container["AppContainer (app/api/dependencies.py)"]
    Container --> ChatService["ChatService Orchestrator (app/orchestration/chat_service.py)"]

    ChatService -->|"1-2. Sanitize & Classify"| QP["DefaultQueryProcessor"]
    ChatService -->|"3. Readiness & Strategy"| Router["RetrievalStrategyRouter"]
    ChatService -->|"4. Retrieve Evidence"| Retriever["SQLiteDataRetriever"]
    Retriever --> Repo["SQLiteDataRepository"]
    Repo --> Connector["SQLiteDatabaseConnector (Read-Only)"]
    Connector --> DB[("uttarakhand.db (SQLite 3)")]

    ChatService -->|"5. Deduplicate & Budget"| Ctx["DefaultContextManager"]
    ChatService -->|"6. Grounded Generation"| LLM["GeminiProvider"]
    LLM --> GeminiAPI["Google Gemini API"]
    ChatService -->|"7. Citation & Secret Validation"| Val["GroundedResponseValidator"]

    ChatService -.->|"Structured JSON Logs"| Logs["logs/app.log & logs/error.log"]
```

### Layer Responsibilities

| Layer | Module(s) | Key Symbols | Responsibility |
| :--- | :--- | :--- | :--- |
| **Core** | `app/core/` | `Settings`, `AppError`, `configure_logging`, `detect_lan_ipv4`, `mask_secrets`, `InMemoryRateLimiter` | `.env` configuration, domain exceptions, JSON rotating logs with secret scrubbing, LAN IP detection, input hygiene, and rate limiting. |
| **API & ASGI** | `app/main.py`, `app/api/` | `create_app`, `run_server`, `AppContainer`, `RequestContextMiddleware`, `register_exception_handlers` | App factory, startup/shutdown lifespan, CORS, `X-Request-ID`, body size & rate limits, exception-to-HTTP mapping, and route handlers. |
| **Database** | `app/database/` | `DatabaseConnector`, `PlaceholderDatabaseConnector`, `SQLiteDatabaseConnector`, `DatabaseStatus`, `DatabaseCapabilities` | Connection lifecycle, read-only enforcement, live health checks, capability advertisement, and non-sensitive source metadata. |
| **Repositories** | `app/repositories/` | `DataRepository`, `PlaceholderDataRepository`, `SQLiteDataRepository` | Driver-specific read-only data access, schema inspection, SQL aggregations, filtered counts, and ranked parameterized searches. |
| **Retrieval** | `app/retrieval/` | `RetrievalStrategyRouter`, `DataRetriever`, `PlaceholderDataRetriever`, `SQLiteDataRetriever` | Capability-driven strategy selection (`STRUCTURED`, `LEXICAL`, `SEMANTIC`, `HYBRID`, `UNCONFIGURED`) and record retrieval. |
| **Query** | `app/query/` | `DefaultQueryProcessor`, `ProcessedQuery`, `QueryIntent` | Whitespace/control-char cleanup, length limits, prompt-injection detection, keyword extraction, and query intent classification. |
| **Context** | `app/context/` | `DefaultContextManager`, `ContextBundle` | Deduplication of retrieved records, `[n] (source: ...)` block formatting, and enforcement of `MAX_CONTEXT_CHARS`. |
| **LLM** | `app/llm/` | `LLMProvider`, `GeminiProvider`, `SYSTEM_GROUNDING_INSTRUCTION`, `build_grounded_user_prompt` | Async Gemini calls with `asyncio.wait_for` timeout, bounded exponential backoff retries, usage capture, and secret-safe error text. |
| **Validation** | `app/validation/` | `GroundedResponseValidator`, `ValidatedResponse` | Empty-output guard, secret redaction, abstention on empty context, and `[n]` citation range verification. |
| **Orchestration** | `app/orchestration/` | `ChatService`, `PipelineReadiness`, `ChatResult` | End-to-end 7-stage execution pipeline and live readiness calculation across App, DB, Retriever, and Gemini. |
| **Frontend** | `frontend/` | `index.html`, `styles.css`, `app.js` | Status badges (`Application`, `Gemini`, `Database`, `Chatbot`), setup banner, chat composer, and source/request-ID rendering. |

---

## 4. Startup & Network Lifecycle Flow

The server can be launched in either of two ways:
- **Via module entry point:** `.\.venv\Scripts\python.exe -m app.main` (invokes `run_server()`, reading `APP_HOST` and `APP_PORT` from `Settings`).
- **Via Uvicorn CLI:** `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`.

### Startup & Shutdown Sequence

```mermaid
sequenceDiagram
    participant CLI as Terminal / Uvicorn
    participant Main as app/main.py
    participant Config as app/core/config.py
    participant Net as app/core/network.py
    participant Deps as app/api/dependencies.py
    participant DB as SQLiteDatabaseConnector
    participant SQLite as uttarakhand.db

    CLI->>Main: Import app.main (create_app)
    Main->>Deps: get_app_container() -> build_app_container()
    Deps->>Config: get_settings() (loads .env)
    Deps->>Deps: _build_database_components(settings)
    Note over Deps: Wires SQLiteDatabaseConnector, SQLiteDataRepository, SQLiteDataRetriever
    Main->>Main: configure_logging() with SecretMaskingFilter
    Main->>Net: detect_lan_ipv4() for dynamic CORSMiddleware origins
    Main->>Main: Attach CORSMiddleware, RequestContextMiddleware, ExceptionHandlers, Routes

    CLI->>Main: Enter FastAPI lifespan startup
    Main->>DB: connector.connect()
    DB->>SQLite: Verify header & open file:uttarakhand.db?mode=ro + PRAGMA query_only=ON
    SQLite-->>DB: Schema verified (1 table: articles)
    Main->>Net: detect_lan_ipv4() -> build_server_urls()
    Main->>CLI: Print Local URL & Network URL banner + log app_startup

    Note over CLI,Main: Server handles HTTP requests on 0.0.0.0:8000

    CLI->>Main: Shutdown signal (CTRL+C)
    Main->>DB: connector.disconnect()
    Main->>Main: shutdown_logging()
```

### How LAN IPv4 Detection Works (`app/core/network.py`)

1. **`_detect_via_route_probe()`:** Opens a UDP socket and calls `connect()` against probe targets (`10.255.255.255:1`, `192.0.2.1:80`, `8.8.8.8:80`)—no packets are transmitted by UDP `connect()`—to ask the OS routing table which outbound IPv4 interface is active. This avoids picking virtual host-only adapters such as VirtualBox (`192.168.56.1`).
2. **`_detect_via_hostname()` (offline fallback):** Calls `socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)`, filters out loopback (`127.0.0.0/8`), link-local (`169.254.0.0/16`), and unspecified (`0.0.0.0`) addresses, and prioritizes private RFC1918 addresses while deprioritizing `.1` virtual bridge addresses.
3. **CORS for LAN clients:** `create_app()` appends `http://<detected-lan-ip>:<port>` to `CORSMiddleware.allow_origins` alongside `allow_origin_regex` matching localhost and RFC1918 private subnets (`10.x.x.x`, `172.16-31.x.x`, `192.168.x.x`).

---

## 5. End-to-End Request Flows

### A. Frontend Load & Health Check (`GET /` and `GET /api/health`)

1. The browser loads `GET /` (`frontend/index.html`), `/static/styles.css`, and `/static/app.js`.
2. On `DOMContentLoaded` (and when clicking **Refresh**), `app.js` calls `GET /api/health` using relative URLs (working identically from `http://127.0.0.1:8000` and `http://<lan-ip>:8000`).
3. `build_health_response()` (`app/api/routes/health.py`) invokes:
   - `container.connector.health_check()` -> executes a live read-only `SELECT 1` on `uttarakhand.db`.
   - `container.chat_service.get_readiness()` -> verifies `application_ready`, `database_connected`, `retriever_ready`, `gemini_configured`, and computes `chatbot_ready = database_connected and retriever_ready and gemini_configured` (`phase="active"` when ready, `"phase_1_setup"` otherwise).
4. The frontend updates all four status badges (`Application: Ready`, `Gemini: Configured`, `Database: Connected (sqlite)`, `Chatbot: Ready`) and hides the setup warning banner when `chatbot_ready` is `true`.

### B. Chat Query Execution Pipeline (`POST /api/chat`)

```mermaid
sequenceDiagram
    participant UI as Browser / API Client
    participant MW as RequestContextMiddleware
    participant API as POST /api/chat
    participant CS as ChatService
    participant QP as DefaultQueryProcessor
    participant RT as RetrievalStrategyRouter
    participant RET as SQLiteDataRetriever
    participant REPO as SQLiteDataRepository
    participant CTX as DefaultContextManager
    participant LLM as GeminiProvider
    participant VAL as GroundedResponseValidator

    UI->>MW: POST /api/chat {"message": "..."}
    MW->>MW: Assign X-Request-ID, check body <= 65536B, check rate limit (60/min)
    MW->>API: Forward request with security headers
    API->>CS: await chat_service.execute(payload.message)

    CS->>QP: Stage 1-2: process(raw_message)
    Note over QP: Strip control chars, check length, detect prompt injection, classify intent
    CS->>RT: Stage 3: get_readiness() & select_plan(connector, query)
    Note over RT: Returns RetrievalStrategy.STRUCTURED (limit=5) when connected

    CS->>RET: Stage 4: await retrieve(query, plan)
    RET->>REPO: await fetch_records(query, limit=5)
    Note over REPO: asyncio.to_thread -> schema, SQL aggregates, filtered counts, ranked LIKE rows
    REPO-->>CS: list[RetrievedRecord]

    CS->>CTX: Stage 5: prepare(query, records)
    alt 0 records matched
        CS-->>API: ChatResult(status="insufficient_evidence", grounded=false, sources=[])
    else >= 1 records matched
        CS->>LLM: Stage 6: await generate(LLMRequest)
        Note over LLM: Grounded prompt v1.0.0 -> Gemini API (timeout + bounded retry)
        LLM-->>CS: LLMResponse
        CS->>VAL: Stage 7: validate(llm_response, context_bundle)
        Note over VAL: Check non-empty, scrub secrets, verify [n] citations in 1..N
        VAL-->>CS: ValidatedResponse
        CS-->>API: ChatResult(status="answered", grounded=true, sources=[...])
    end

    API-->>MW: ChatResponse JSON
    MW-->>UI: HTTP 200 + X-Request-ID + security headers
```

### How SQLite Retrieval Answers Both Analytical and Content Queries

Inside `SQLiteDataRepository` (`app/repositories/sqlite.py`), queries are handled without modifying `uttarakhand.db`:
- **Schema & Aggregate Queries** (triggered when `requires_aggregation` is `True`, intent is `AGGREGATION`/`COMPARISON`, a table name is mentioned, or schema/distribution keywords appear):
  - **`_schema` record (`score=1.0`):** Table names, column names/types, and exact row counts from `sqlite_master`, `PRAGMA table_info`, and `SELECT COUNT(*)`.
  - **`_aggregates` record (`score=0.98`):** Live SQL `MIN`, `MAX`, `AVG` on numeric columns, date bounds (`MIN/MAX` on `published_at`, `scraped_at`), and top-10 `GROUP BY` frequency counts for categorical text columns (`language`, `sentiment_label`, `publisher`, `districts`, `aspects`, etc.).
  - **`_filtered_counts` record (`score=0.97`):** Exact SQL `COUNT(*)` for individual non-generic search terms plus the combined `AND` count when multiple terms match.
- **Row-Level Content Search (`_search_table_rows`):**
  - Uses parameterized (`?`) `LOWER(CAST(col AS TEXT)) LIKE ?` queries across text columns, ranked directly in SQL by matched-term count (`_match_cnt DESC`) and recency (`published_at DESC`), then scored in Python using field priority weights (`title`, `districts`, `matched_keywords`, `publisher`, `aspects`, `sentiment_label`, `summary`, etc.).
  - Returns `[]` when a specific non-schema query matches zero rows, causing `ChatService` to short-circuit cleanly with `status="insufficient_evidence"` without making an unnecessary Gemini API call.

---

## 6. Database Schema & Read-Only Protections

- **Database file:** `uttarakhand.db` (`22,089,728` bytes, SQLite `3.50.4`, `PRAGMA integrity_check` = `ok`).
- **Read-only guarantees (`app/database/sqlite.py`):**
  - `resolve_sqlite_path()` rejects `:memory:` URIs and non-SQLite URI schemes.
  - `_validate_sqlite_file()` verifies the file exists and starts with `b"SQLite format 3\x00"` (never creating a new empty file).
  - Opens connections with `sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)` and executes `PRAGMA query_only = ON;` protected by a `threading.RLock`.

### `articles` Table (`3,312` Rows)

| Column | Type | Notes |
| :--- | :--- | :--- |
| `id` | `TEXT` | Primary Key |
| `url` | `TEXT` | `NOT NULL` |
| `canonical_url` | `TEXT` | `NOT NULL` (unique index `idx_articles_canonical`) |
| `source_name` | `TEXT` | Indexed (`idx_articles_source`) |
| `publisher` | `TEXT` | News publisher (e.g., `Hindustan`, `Amar Ujala`, `Dainik Bhaskar`) |
| `discovery` | `TEXT` | Discovery channel (`gnews`, `city_archive`, `rss`) |
| `title` | `TEXT` | Article headline |
| `summary` | `TEXT` | Article summary |
| `text` | `TEXT` | Full article body |
| `language` | `TEXT` | `hi` (`3,029`) / `en` (`283`) |
| `published_at` | `TEXT` | ISO timestamp (indexed `idx_articles_published`) |
| `scraped_at` | `TEXT` | ISO scrape timestamp |
| `districts` | `TEXT` | Pipe-delimited Uttarakhand districts |
| `aspects` | `TEXT` | Pipe-delimited topic categories |
| `matched_keywords` | `TEXT` | Pipe-delimited matched keywords |
| `extractor` | `TEXT` | Text extraction tool (`trafilatura`, `newspaper4k`) |
| `word_count` | `INTEGER` | Article word count |
| `sentiment_label` | `TEXT` | `neutral` (`1,772`), `negative` (`1,007`), `positive` (`533`) |
| `sentiment_score` | `REAL` | Sentiment score |
| `image_url` | `TEXT` | Article image URL |

---

## 7. Security, Error Handling & Configuration

### Security Controls
- **Secret isolation:** Sensitive settings (`GEMINI_API_KEY`, `DATABASE_URI`) are stored in `Pydantic` `SecretStr` and masked in logs (`SecretMaskingFilter` + `mask_secrets()`), error responses, and LLM error messages.
- **Prompt & output hygiene:** `DefaultQueryProcessor` strips unsafe control characters, enforces `MAX_QUERY_LENGTH`, and blocks instruction-override or secret-exfiltration attempts (`SecurityViolationError`, HTTP `400`). `SYSTEM_GROUNDING_INSTRUCTION` treats retrieved context and questions as untrusted data, and `GroundedResponseValidator` verifies `[n]` citations against retrieved records and scrubs secrets.
- **HTTP protection:** `RequestContextMiddleware` assigns `X-Request-ID`, rejects request bodies `> 65,536` bytes (`413`), rate-limits `POST /api/chat` per client IP (`429`), and attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.

### Centralized Exception Mapping (`app/core/exceptions.py`)

| Exception | HTTP Status | Error Code | Trigger |
| :--- | :---: | :--- | :--- |
| `ValidationError` | `400` | `validation_error` | Empty, non-string, or oversized query |
| `SecurityViolationError` | `400` | `security_violation` | Prompt-injection / secret-exfiltration attempt |
| `RateLimitExceededError` | `429` | `rate_limit_exceeded` | Per-IP rate limit exceeded |
| `ConfigurationError` | `503` | `configuration_error` | Invalid or unsupported `.env` configuration |
| `DatabaseUnavailableError` | `503` | `database_unavailable` | Missing/invalid DB file or disconnected DB |
| `PipelineNotReadyError` | `503` | `pipeline_not_ready` | DB/retriever or Gemini not ready (`status="not_ready"`) |
| `LLMConfigurationError` | `503` | `llm_not_configured` | Missing or rejected Gemini API key (`401`/`403`) |
| `RetrievalError` | `502` | `retrieval_error` | SQLite query failure during retrieval |
| `LLMResponseError` | `502` | `llm_invalid_response` | `400` payload, safety-blocked, or empty Gemini reply |
| `ResponseValidationError` | `502` | `response_validation_error` | Empty output or out-of-range `[n]` citation |
| `LLMTimeoutError` | `504` | `llm_timeout` | Gemini request exceeded timeout across retries |
| `LLMRateLimitError` | `429` | `llm_rate_limited` | Upstream Gemini `429` quota/rate limit exhausted |

### Environment Variables (`app/core/config.py`)

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `APP_NAME`, `APP_ENV` | Application display name & mode (`development` / `staging` / `production`) | `AI Database Chatbot`, `development` |
| `APP_HOST`, `APP_PORT` | Uvicorn bind host & port | `0.0.0.0`, `8000` |
| `LOG_LEVEL`, `LOG_DIR`, `LOG_MAX_BYTES`, `LOG_BACKUP_COUNT` | Rotating JSON logging settings | `INFO`, `logs`, `5242880`, `5` |
| `MAX_QUERY_LENGTH`, `MAX_CONTEXT_CHARS`, `RATE_LIMIT_PER_MINUTE` | Query, context budget, and per-IP chat limits | `2000`, `12000`, `60` |
| `CORS_ALLOWED_ORIGINS` | Base allowed CORS origins (LAN IP origin added dynamically) | `http://127.0.0.1:8000,http://localhost:8000` |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES`, `GEMINI_TEMPERATURE` | Google Gemini configuration (`SecretStr` for key) | `None`, `gemini-2.5-flash` (overridden in `.env`), `20.0`, `2`, `0.1` |
| `DATABASE_TYPE`, `DATABASE_URI`, `DATABASE_NAME`, `DATABASE_TIMEOUT_SECONDS` | Database backend selection and read-only SQLite URI/timeout | `None`, `None`, `None`, `3.0` |

---

## 8. Running & Testing

### Start the Server
```powershell
.\.venv\Scripts\python.exe -m app.main
```
Or explicitly via Uvicorn:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest
```
All `39` tests in `tests/` run offline using `tests/conftest.py` (`isolated_env`) to isolate `.env` secrets and redirect logs into temporary pytest directories.
