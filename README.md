# Disaster Intelligence Assistant

A chatbot that fuses three capabilities into one supervisor-routed agent:

| Capability                    | Backend                                                                          | What it answers                                                    |
| ----------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| **Knowledge (RAG)**           | Disaster-themed `.md` corpus → ChromaDB → optional Cohere rerank                 | "Why are tropical cyclones deadly?" / "How do levees fail?"        |
| **Statistics (MCP + Pandas)** | Kaggle natural-disasters CSV loaded into a Pandas DataFrame, exposed via FastMCP | "Top 10 deadliest earthquakes" / "Floods in Bangladesh since 2000" |
| **Both, in parallel**         | LangGraph supervisor fans out to both workers and merges results                 | "Why do cyclones kill so many, and which countries suffered most?" |

This is the **module 6 final** assignment — a unification of `module_3.2_rag`
(re-implemented in Python) and `module_3.4_mcp` (reused scaffolding) plus a
new MCP server that queries the Kaggle EOSDIS disasters dataset.

## Architecture

```
                                            ┌─────────────┐
                                       ┌───►│  RAG MCP    │── Chroma + LLM
            ┌────────────┐  rag        │    │  (subprocess)│   citations [n]
   user ──► │ Supervisor ├─────────────┤    └─────────────┘
            └─────┬──────┘  disaster   │    ┌─────────────┐
                  │                    └───►│ Disaster MCP│── Pandas DataFrame
                  │  both (parallel)        │ (subprocess)│   query/aggregate
                  ▼                         └─────────────┘
              merge_node ──────► AI message + citations expander
```

- **Streamlit UI** — sidebar provider selector, streaming step visibility,
  citations panel under each answer.
- **LangGraph** — `StateGraph` with parallel fan-out (returning a list from
  the conditional edge runs nodes concurrently).
- **MCP** — both servers run as Python stdio subprocesses; the agent layer
  loads tools from both via `MultiServerMCPClient`.
- **LLM provider** — Anthropic and OpenAI both supported, switchable from
  the sidebar without restart.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency and
environment management. Install it first:

```bash
brew install uv          # macOS
# or: curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then:

```bash
bash setup.sh                          # uv sync + .env scaffold
# (or directly: uv sync)
cp .env.example .env                   # then edit it (see below)
uv run python scripts/download_data.py # pulls the Kaggle CSV
uv run python -m scripts.ingest_docs   # builds the Chroma index
uv run streamlit run app.py
```

`uv run` resolves the project's `.venv` per invocation and auto-loads `.env`
— no `source .venv/bin/activate` needed.

### Required environment variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic Claude (default provider). Uses local ONNX embeddings — no OpenAI key needed. |
| `OPENAI_API_KEY` | OpenAI provider (`LLM_PROVIDER=openai`). Also selects `text-embedding-3-small` for RAG. |
| `LLM_PROVIDER` | `anthropic` (default) or `openai`. Controls both chat model and embeddings. |
| `KAGGLE_USERNAME` + `KAGGLE_KEY` | Required by `scripts/download_data.py`. Get from https://www.kaggle.com/settings → Create New API Token. |
| `COHERE_API_KEY` | *Optional.* Enables Stage-2 reranking in the RAG pipeline. |

## Using the MCP servers in Claude / Cursor / VS Code

Both MCP servers can be connected to any MCP-compatible client (Claude Desktop,
Claude Code CLI, Cursor, VS Code + Copilot). See **[MCP_CLIENTS.md](MCP_CLIENTS.md)**
for copy-paste configs, or generate them for your machine:

```bash
uv run python scripts/mcp_config.py              # all clients
uv run python scripts/mcp_config.py --client claude-desktop
uv run python scripts/mcp_config.py --client claude-code
```

## Sample queries

- **RAG only:** "What dominates earthquake mortality?"
- **CSV only:** "Compare total cyclone deaths in Myanmar, the Philippines, and the United States."
- **Both:** "Why are tropical cyclones so deadly, and which countries had the most cyclone deaths between 2000 and 2020?"
- **End / off-topic:** "Hi" → returns a help message with example queries.

## Tests

```bash
uv run pytest -q
```

Coverage spans:

- `test_disaster_mcp.py` — every Pandas tool against a 20-row fixture CSV;
  exercises filters, aggregation, row caps, edge cases.
- `test_rag_pipeline.py` — loader, chunker, ingestion, retrieval (with a
  deterministic bag-of-words fake embedding), and generation with a
  `FakeListChatModel`.
- `test_rag_mcp.py` — MCP-tool contract: shape, JSON-cleanness, empty input.
- `test_agent_integration.py` — LangGraph routing across rag / disaster /
  both / end with worker stubs and a fake supervisor LLM.

No real LLM keys are needed for the test suite.

## Project layout

```
agents/         Supervisor + 2 workers + StateGraph
mcp_servers/
  disaster/     FastMCP server over a Pandas DataFrame of the Kaggle CSV
  rag/          FastMCP server wrapping the RAG pipeline
rag/            Loaders, chunking, vectorstore, retriever, generator, pipeline
scripts/        download_data.py, ingest_docs.py
data/
  docs/         Bundled disaster knowledge .md files (committed)
  csv/          Kaggle CSV (gitignored — created by download_data.py)
  chroma/       Chroma persistence directory (gitignored)
tests/          pytest suite + fixtures (mini CSV + 3 fixture markdowns)
```

## Reference

- Source modules:
  - `module_3.2_rag` — TypeScript two-stage RAG (design ported to Python here).
  - `module_3.4_mcp` — Python LangGraph + FastMCP supervisor pattern (scaffolding reused here).
- Kaggle dataset: `brsdincer/all-natural-disasters-19002021-eosdis` (default;
  override with `--dataset OWNER/NAME` on `download_data.py`).
