# CLAUDE.md

Project conventions and architecture notes for Claude Code agents working in
this repo.

## Architecture in one paragraph

A LangGraph supervisor classifies each user query into `rag`, `disaster`,
`both`, or `end`. Specialist worker nodes each call their own MCP server (RAG
over Chroma, or Pandas-over-Kaggle-CSV); a `merge_node` concatenates results.
Both MCP servers run as Python stdio subprocesses spawned by
`MultiServerMCPClient` per-call. Provider switching (Anthropic ↔ OpenAI) is
done via env vars written by the Streamlit sidebar; `config.get_llm()` and
`config.get_agent_llm()` re-read the env at every call so the change takes
effect without a restart.

## Conventions

- **Module layout** mirrors `module_3.4_mcp`. New MCP servers live in
  `mcp_servers/<name>/server.py`; new agents in `agents/<name>_agent.py`.
- **MCP tool returns** must be JSON-serializable and bounded in size. Each
  Pandas tool caps rows at `MAX_SAMPLE_ROWS` and groups at `MAX_GROUPS`.
- **Citations** flow as structured dicts (`{id, source, snippet}`) through
  `state["rag_citations"]` so the UI can render them. The visible answer
  preserves inline `[n]` markers from the LLM verbatim.
- **No hidden globals** — RAGPipeline takes its vectorstore + LLM via
  constructor; the disaster server's DataFrame is the only module-level
  cache, and tests reset it via `_reset_df_cache()`.
- **Async everywhere** in the agent layer (LangGraph + LangChain agents).
  Tool functions are `async def` even when their body is synchronous, so
  the MCP framework can await them uniformly.

## Testing

- `uv run pytest -q` from the project root. Pytest config lives in
  `pyproject.toml` (`[tool.pytest.ini_options]`, `asyncio_mode = auto`).
- All tests run **without** real LLM or Kaggle keys. Tests use
  `FakeListChatModel`, `DeterministicWordEmbedding`, and a 20-row fixture
  CSV.
- `tests/conftest.py` zeroes `COHERE_API_KEY` / `OPENAI_API_KEY` /
  `ANTHROPIC_API_KEY` to `""` so `config.py`'s `load_dotenv(override=False)`
  cannot resurrect them mid-test. Don't assert on env-var presence — gate
  behavior on injected dependencies.
- New MCP tools: add a unit test that exercises (a) the happy path, (b) at
  least one edge case (empty input, unknown filter), and (c) the row/group
  cap if the tool returns rows.

## How LLM providers are switched

`Streamlit sidebar → os.environ["LLM_PROVIDER"] = ... → config._provider()
reads it at call time → ChatAnthropic / ChatOpenAI is constructed`.

Do **not** cache LLM client instances — the provider must be re-resolved on
each call to honor sidebar changes.

## Streamlit ↔ asyncio

We use `asyncio.run(_run_graph_with_steps(...))` inside the Streamlit run
loop, mirroring `module_3.4_mcp`. Avoid `nest_asyncio` unless a concrete
failure appears. Streamlit creates a fresh thread per script run, so each
`asyncio.run` gets a clean event loop.

## When changing the disaster MCP server

- If you add a new tool, also add it to the system prompt list in
  `agents/disaster_agent.py` so the agent knows it exists.
- Column names in the dataset have changed across Kaggle snapshots; if the
  dataset structure shifts, extend `mcp_servers/disaster/dataset.py`'s
  `COLUMN_MAP` and re-run `pytest tests/test_disaster_mcp.py`.

## When changing the RAG corpus

- Drop new `.md` / `.pdf` files into `data/docs/`.
- Re-run `python -m scripts.ingest_docs` (default behaviour resets the
  collection — pass `--no-reset` to append instead).
- The `source` metadata used in citations is the path **relative to
  `data/docs/`**, so don't move files around without re-ingesting.
