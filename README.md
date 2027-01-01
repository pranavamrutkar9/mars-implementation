# Multi-Agent Research System

An end-to-end AI research system powered by Google Gemini (`gemini-2.5-flash`), LangChain, and Tavily. It decomposes complex topics into sub-questions, retrieves and deduplicates sources with credibility scoring, scrapes webpages concurrently with SSRF protection, synthesizes evidence and contradictions, verifies inline citations against a source registry, and runs a critic feedback loop with up to two revisions.

## Architecture

```
Topic + Depth (Quick / Standard / Deep)
   │
   ▼
[1. Query Decomposition] ──► Sub-questions (1–5 based on depth)
   │
   ▼
[2. Concurrent Web Search & Source Registry]
   │  • Tavily search per sub-question
   │  • Canonical URL deduplication + S1..Sn IDs
   │  • Domain, HTTPS, publication & retrieval timestamps, credibility scoring
   ▼
[3. Concurrent Scraping & Evidence Synthesis]
   │  • SSRF-protected Requests + BeautifulSoup (with Tavily extract fallback)
   │  • Structured findings attributed to [S#] + cross-source contradictions
   ▼
[4. Writer Chain] ──► Markdown report grounded in verified [S#] citations
   │
   ▼
[5. Citation Validation + Critic Feedback Loop (max 2 revisions)]
   │  • Validates every [S#] and URL against SourceRegistry
   │  • Scores Factual Accuracy, Citation Quality, Completeness & Relevance
   ▼
[6. ResearchReport + SQLite History + MD / PDF / DOCX Exports]
```

## Project Structure

- `pipeline.py` — End-to-end orchestration (`run_research_pipeline`), citation validator, depth modes, and CLI entrypoint.
- `agents.py` — Gemini model setup, search/reader agent builders, and structured chains (decomposer, evidence analyzer, writer, revision, critic).
- `tools.py` — Input validation, SSRF-safe URL validation, exponential backoff retries, content-type/size limits, credibility scoring, and concurrent scraping.
- `models.py` — Pydantic models (`ResearchDepth`, `SourceRegistry`, `ResearchFinding`, `Contradiction`, `CriticEvaluation`, `ResearchReport`, etc.).
- `prompts/prompts.py` — System prompts for all agents and structured chains.
- `storage.py` — SQLite persistence (`ResearchHistoryStore`) for saving and revisiting sessions.
- `exporters.py` — Report exporters for Markdown, PDF (`fpdf2`), and Word (`python-docx`).
- `telemetry.py` — Stage timing, logging (`research_pipeline.log`), and thread-safe token/cost tracking.
- `app.py` — Streamlit web interface with research controls, tabs, exports, and history sidebar.
- `tests/` — Unit, agent/chain, and end-to-end pipeline tests (`pytest`).

## Setup

1. Create and activate the virtual environment:
   ```powershell
   uv venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install pinned dependencies:
   ```powershell
   uv pip install -r requirements.txt
   ```
3. Configure API keys:
   ```powershell
   copy .env.example .env
   ```
   Fill in `GOOGLE_API_KEY` and `TAVILY_API_KEY` inside `.env`.

## Usage

### Streamlit Web App
```powershell
streamlit run app.py
```

### CLI Pipeline
```powershell
python pipeline.py
```

### Depth Modes
- **Quick**: 1 sub-question, up to 3 results, scrapes top 2 sources, max 1 revision.
- **Standard**: Up to 3 sub-questions, 5 results/query, scrapes top 4 sources, max 2 revisions.
- **Deep**: Up to 5 sub-questions, 6 results/query, scrapes top 6 sources, max 2 revisions.

## Running Tests

```powershell
pytest -v
```
