"""Central configuration for the Disaster Intelligence Assistant.

Adapted from module_3.4_mcp/config.py. Adds:
  - DISASTER_MCP / RAG_MCP server specs (stdio subprocesses)
  - DATA_DIR / CHROMA_DIR / DISASTER_CSV_PATH
  - get_embeddings() helper
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
CSV_DIR = DATA_DIR / "csv"
CHROMA_DIR = DATA_DIR / "chroma"

# Default disaster CSV produced by scripts/download_data.py.
# scripts/download_data.py writes the resolved file path to data/csv/active.txt
# so the MCP server can pick up whichever file Kaggle published.
ACTIVE_CSV_POINTER = CSV_DIR / "active.txt"

# ── LLM models ────────────────────────────────────────────────────────────────
# Supervisor: structured-output routing (one short call per request).
ANTHROPIC_MODEL = "claude-sonnet-4-6"
OPENAI_MODEL = "gpt-4o"

# Agent ReAct loops: many calls with large tool responses → cheaper/faster model.
ANTHROPIC_AGENT_MODEL = "claude-haiku-4-5-20251001"
OPENAI_AGENT_MODEL = "gpt-4o-mini"

LLM_PROVIDERS: dict[str, list[str]] = {
    "anthropic": ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5-20251001"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
}

EMBEDDING_MODEL = "text-embedding-3-small"  # used only when OPENAI_API_KEY is set


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "anthropic").lower()


def get_llm(provider: str | None = None, model: str | None = None):
    """Supervisor LLM. Reads env at call time so the sidebar selection is honored."""
    p = provider or _provider()
    m = model or os.getenv("LLM_MODEL") or None

    if p == "openai":
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(model=m or OPENAI_MODEL, temperature=0)

    from langchain_anthropic import ChatAnthropic  # noqa: PLC0415

    return ChatAnthropic(model=m or ANTHROPIC_MODEL, temperature=0)


def get_agent_llm(provider: str | None = None):
    """Lightweight LLM used inside ReAct tool-calling loops."""
    p = provider or _provider()

    if p == "openai":
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(model=OPENAI_AGENT_MODEL, temperature=0)

    from langchain_anthropic import ChatAnthropic  # noqa: PLC0415

    return ChatAnthropic(model=ANTHROPIC_AGENT_MODEL, temperature=0)


def get_embeddings():
    """Return an embeddings model matching the active LLM_PROVIDER.

    openai   → text-embedding-3-small (requires OPENAI_API_KEY)
    anthropic → chromadb's bundled ONNX all-MiniLM-L6-v2 (no API key needed)
    """
    if _provider() == "openai":
        from langchain_openai import OpenAIEmbeddings  # noqa: PLC0415

        return OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Anthropic (or any non-OpenAI provider): use the local ONNX embedder that
    # chromadb ships. Downloads all-MiniLM-L6-v2 once to ~/.cache/chroma/.
    from langchain_core.embeddings import Embeddings  # noqa: PLC0415
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction  # noqa: PLC0415

    class _LocalEmbeddings(Embeddings):
        def __init__(self) -> None:
            self._fn = DefaultEmbeddingFunction()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float(x) for x in v] for v in self._fn(texts)]

        def embed_query(self, text: str) -> list[float]:
            return [float(x) for x in self._fn([text])[0]]

    return _LocalEmbeddings()


# ── MCP server specs ──────────────────────────────────────────────────────────
# Both servers run as Python subprocesses over stdio. langchain-mcp-adapters'
# MultiServerMCPClient spawns and manages them.
# PYTHONPATH must include the project root so subprocesses can import `config`,
# `rag`, etc. — Python only adds the *script's* directory to sys.path, not the
# project root, when a script is run by absolute path.
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}

_DISASTER_SERVER = PROJECT_ROOT / "mcp_servers" / "disaster" / "server.py"
DISASTER_MCP = {
    "command": sys.executable,
    "args": [str(_DISASTER_SERVER)],
    "transport": "stdio",
    "env": _SUBPROCESS_ENV,
}

_RAG_SERVER = PROJECT_ROOT / "mcp_servers" / "rag" / "server.py"
RAG_MCP = {
    "command": sys.executable,
    "args": [str(_RAG_SERVER)],
    "transport": "stdio",
    "env": _SUBPROCESS_ENV,
}

# ── Streamlit ────────────────────────────────────────────────────────────────
APP_TITLE = "Disaster Intelligence Assistant"
APP_ICON = "🌪️"
MAX_CHAT_HISTORY = 20
