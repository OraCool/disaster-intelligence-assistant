# Using the MCP Servers in External Clients

This project exposes two MCP servers over stdio:

| Server | Script | What it provides |
|---|---|---|
| `disaster-rag` | `mcp_servers/rag/server.py` | `search_disaster_knowledge`, `list_rag_sources` |
| `disaster-csv` | `mcp_servers/disaster/server.py` | `query_disasters_by_country`, `top_disasters_by_deaths`, `get_disaster_stats`, … |

## Prerequisites

1. `uv sync` — project `.venv` must exist.
2. `uv run python -m scripts.ingest_docs` — Chroma index must be built (needed by `disaster-rag`).
3. `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` for the OpenAI provider) available.

## Generate configs automatically

```bash
uv run python scripts/mcp_config.py              # all clients
uv run python scripts/mcp_config.py --client claude-desktop
uv run python scripts/mcp_config.py --client claude-code
uv run python scripts/mcp_config.py --client cursor
uv run python scripts/mcp_config.py --client vscode
```

The script fills in **absolute paths** for your machine. Copy-paste the output
directly into the relevant config file.

---

## Claude Desktop

Config file (macOS): `~/Library/Application Support/Claude/claude_desktop_config.json`  
Config file (Windows): `%APPDATA%\Claude\claude_desktop_config.json`

Merge the `mcpServers` block (from `mcp_config.py --client claude-desktop`) into
that file, replacing `<your-anthropic-key>` with your real key, then **restart
Claude Desktop**.

```jsonc
{
  "mcpServers": {
    "disaster-rag": {
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/rag/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    },
    "disaster-csv": {
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/disaster/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic"
      }
    }
  }
}
```

---

## Claude Code (CLI)

```bash
claude mcp add \
  -e PYTHONPATH="/abs/path/to/project" \
  -e LLM_PROVIDER="anthropic" \
  -e ANTHROPIC_API_KEY="sk-ant-..." \
  -- disaster-rag /abs/path/to/.venv/bin/python /abs/path/to/mcp_servers/rag/server.py

claude mcp add \
  -e PYTHONPATH="/abs/path/to/project" \
  -e LLM_PROVIDER="anthropic" \
  -- disaster-csv /abs/path/to/.venv/bin/python /abs/path/to/mcp_servers/disaster/server.py
```

Flags:
- `--scope project` — stores config in `.claude/settings.json` (checked in, shared with team).
- `--scope user` — stores in `~/.claude/settings.json` (personal, applies to all projects).
- Default is project scope.

Verify: `claude mcp list`

---

## Cursor

Project-local: `.cursor/mcp.json`  
Global: `~/.cursor/mcp.json`

```jsonc
{
  "mcpServers": {
    "disaster-rag": {
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/rag/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    },
    "disaster-csv": {
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/disaster/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic"
      }
    }
  }
}
```

Reload the window after saving (`Cmd+Shift+P` → *Reload Window*).

---

## VS Code + GitHub Copilot

Requires VS Code ≥ 1.99 and the GitHub Copilot extension.  
Enable MCP: add `"chat.mcp.enabled": true` to your VS Code settings.

Project-local config: `.vscode/mcp.json`

```jsonc
{
  "servers": {
    "disaster-rag": {
      "type": "stdio",
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/rag/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    },
    "disaster-csv": {
      "type": "stdio",
      "command": "/abs/path/to/.venv/bin/python",
      "args": ["/abs/path/to/mcp_servers/disaster/server.py"],
      "env": {
        "PYTHONPATH": "/abs/path/to/project",
        "LLM_PROVIDER": "anthropic"
      }
    }
  }
}
```

---

## OpenAI provider variant

To use OpenAI models instead of Anthropic, change the env block in any config above:

```jsonc
"env": {
  "PYTHONPATH": "/abs/path/to/project",
  "LLM_PROVIDER": "openai",
  "OPENAI_API_KEY": "sk-proj-..."
}
```

> **Note:** switching providers requires re-building the Chroma index
> (`uv run python -m scripts.ingest_docs`) because the embedding dimensions differ
> (384-dim local ONNX for Anthropic, 1536-dim `text-embedding-3-small` for OpenAI).

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'config'` | `PYTHONPATH` not set | Add `"PYTHONPATH": "/abs/path/to/project"` to env |
| `AuthenticationError` / `401` | Wrong or placeholder API key | Replace `<your-...-key>` with real key |
| `No CSV found` | Kaggle data not downloaded | `uv run python scripts/download_data.py` |
| `Chroma collection is empty` | Docs not ingested | `uv run python -m scripts.ingest_docs` |
| `command not found: python` | Wrong command path | Use absolute path from `scripts/mcp_config.py` |
