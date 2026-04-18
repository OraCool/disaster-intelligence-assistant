"""RAG MCP server.

Wraps the RAGPipeline so the supervisor agent can call it like any other
tool. Keeping retrieval inside its own subprocess isolates Chroma's sqlite
client from the Streamlit event loop and lets us swap retrieval strategies
without touching the agent layer.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from config import CHROMA_DIR, get_agent_llm, get_embeddings
from rag.pipeline import RAGPipeline
from rag.vectorstore import get_vectorstore

mcp = FastMCP("rag")


# Lazy singletons — instantiated on first tool call so import is side-effect-free.
_PIPELINE: RAGPipeline | None = None


def _pipeline() -> RAGPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        store = get_vectorstore(CHROMA_DIR, get_embeddings())
        _PIPELINE = RAGPipeline(vectorstore=store, llm=get_agent_llm())
    return _PIPELINE


def _set_pipeline(pipeline: RAGPipeline | None) -> None:
    """Test helper — inject a fake pipeline (or clear it)."""
    global _PIPELINE
    _PIPELINE = pipeline


@mcp.tool()
async def search_disaster_knowledge(query: str, k: int = 5) -> dict:
    """Search the indexed disaster knowledge base and return a cited answer.

    The answer contains inline ``[n]`` citation markers; the matching
    ``citations`` list maps each marker back to its source filename and
    a short snippet so the UI (or downstream agent) can render attribution.

    Returns: {answer, citations: [{id, source, snippet}], reranked: bool}
    """
    if not query.strip():
        return {"error": "query must not be empty"}
    result = await _pipeline().answer(question=query, k=k)
    return result.to_dict()


@mcp.tool()
async def list_rag_sources() -> list[str]:
    """Distinct source filenames currently indexed in the disaster knowledge base.

    Useful for the LLM to know what's available before searching, or for the
    UI to display a 'corpus contents' panel.
    """
    pipeline = _pipeline()
    # Chroma `.get()` returns all stored metadata without re-embedding.
    raw = pipeline.vectorstore.get(include=["metadatas"])
    sources = {
        meta.get("source", "unknown") for meta in raw.get("metadatas", []) or [] if meta
    }
    return sorted(sources)


if __name__ == "__main__":
    mcp.run(transport="stdio")
