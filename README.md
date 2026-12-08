# AI Database Chatbot

A fast, read-only natural-language Q&A assistant built with **FastAPI**, **Google Gemini (`google-genai`)**, and **SQLite**, supporting **English, Hindi (Devanagari), and Hinglish** queries with multi-turn follow-up resolution, SQL aggregation safety, and strict grounding against hallucination.

> Detailed system design, query pipeline diagrams, and SQLite schema documentation are available in [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md).

---

## Key Features

- **Conversational & Direct Responses:** Responds clearly and directly in the user's language (English, Hindi, or Hinglish) with adaptive formatting (concise replies for lookups/counts, Markdown headings, bullet lists, and tables for comparisons and rankings) without exposing internal SQL/RAG jargon unless explicitly requested.
- **Always-Visible Sources & References:** Displays structured, verifiable source citations (clickable article links, titles, publishers, dates, and database/table provenance) below every factual answer, while keeping conversational replies clean and rejecting fabricated URLs or fake citations.
- **Multilingual Natural-Language Understanding (`app/query/`):** Handles typo normalization, Hinglish transliteration variants (`jile`, `kitne`, `sabse jyada`), intent detection (`lookup`, `aggregation`, `ranking`, `comparison`, `exploratory`, `unavailable`), and optional low-confidence Gemini NLU enrichment.
- **Multi-Turn Follow-Up Context (`app/context/conversation.py`):** Resolves anaphoric pronouns (`it`, `they`, `uska`), entity swaps (`What about Nainital?`), filter refinements (`Only English`), and elaborations (`Tell me more`) within a session.
- **Safe Read-Only SQLite Execution (`app/database/sqlite.py`, `app/retrieval/sql_planner.py`):**
  - Validates SQLite magic header bytes before opening (`mode=ro` URI + `PRAGMA query_only = ON`).
  - Strictly read-only: rejects mutations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`) and validates every identifier against the introspected `SchemaCatalog` using parameterized `?` queries.
- **Zero-Fabrication Guardrails (`app/validation/`):** Abstains cleanly when zero matching records exist or requested concepts (e.g., population, GDP, area) are absent from the dataset; masks any credential patterns in responses and logs.
- **LAN & Local Dev Banner (`app/core/network.py`, `app/main.py`):** Binds Uvicorn to `0.0.0.0:8000`, automatically detects the active LAN IPv4 address, enables LAN-origin CORS, and prints both `Local URL` and `Network URL` on startup.

---

## Project Structure

```text
AI_Database_Chatbot/
├── .env.example                 # Safe configuration template (empty credential placeholders)
├── .gitignore                   # Excludes .env, .venv, logs, caches, and local *.db files
├── PROJECT_ARCHITECTURE.md      # Deep-dive technical & system flow documentation
├── README.md                    # Setup, features, and usage guide
├── pytest.ini                   # Pytest configuration
├── requirements.txt             # Production Python dependencies
├── requirements-dev.txt         # Test/dev dependencies (pytest, httpx)
├── app/
│   ├── main.py                  # FastAPI entrypoint, lifespan DB connect, LAN server runner
│   ├── api/                     # Routes (/api/health, /api/chat), schemas, dependencies, middleware
│   ├── core/                    # Config (.env), logging (masked JSON), LAN IP detection, security
│   ├── database/                # DatabaseConnector ABC + read-only SQLite connector & SchemaCatalog
│   ├── query/                   # Language detection, normalizer, NLU processor, Gemini analyzer
│   ├── context/                 # Context budgeting & session-scoped follow-up conversation manager
│   ├── repositories/            # SQLite dynamic aggregation, ranking, comparison & search repository
│   ├── retrieval/               # Strategy router, SQL planner/validator, SQLite retriever
│   ├── llm/                     # GeminiProvider (retries/timeouts) & natural grounded prompt templates
│   ├── orchestration/           # ChatService orchestrating all pipeline stages
│   └── validation/              # Post-generation citation & secret-masking validator
├── frontend/
│   ├── index.html               # Lightweight chat web UI
│   ├── app.js                   # Session management, safe Markdown & Sources & References renderer
│   └── styles.css               # Responsive dark-mode chat & Markdown table styling
└── tests/                       # Unit, security, SQLite integration, evaluation & answer-style tests
```

---

## Setup Instructions

### 1. Prerequisites

- Python **3.11+** (tested on Python 3.14)
- A **Google Gemini API key**
- A local SQLite database file (for example `uttarakhand.db`, kept locally and **not** tracked in Git)

### 2. Create & Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Runtime dependencies:

```bash
pip install -r requirements.txt
```

With test & development tools (`pytest`, `httpx`):

```bash
pip install -r requirements-dev.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your local credentials and SQLite URI:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

DATABASE_TYPE=sqlite
DATABASE_URI=sqlite:///./uttarakhand.db

APP_HOST=0.0.0.0
APP_PORT=8000
```

Never commit `.env` or share API keys publicly.

---

## Running the Application

Start the server with:

```powershell
.\.venv\Scripts\python.exe -m app.main
```

At startup, the terminal detects your active LAN IPv4 address and prints both access URLs:

```text
AI Database Chatbot server ready:
  Local URL:   http://127.0.0.1:8000
  Network URL: http://<your-local-lan-ip>:8000
```

- **Local Web UI:** `http://127.0.0.1:8000/`
- **Health Check:** `GET http://127.0.0.1:8000/api/health`
- **Chat Endpoint:** `POST http://127.0.0.1:8000/api/chat` (`{"message": "...", "session_id": "..."}`)

---

## Running Tests

Execute the full test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

> Note: Tests referencing `uttarakhand.db` automatically skip if the local dataset file is not present in a fresh clone, while all unit, API, security, and temporary-SQLite integration tests continue to run.
