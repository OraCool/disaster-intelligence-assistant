"""Tests for the RAG MCP server.

The pipeline is replaced with a fake so the tests don't depend on Chroma
or any LLM. We're verifying the MCP-tool contract (shape, JSON-cleanness,
empty-input handling), not retrieval quality — that's covered by
test_rag_pipeline.py.
"""

from __future__ import annotations

import json

import pytest

from mcp_servers.rag import server as rag_server
from mcp_servers.rag.server import (
    _set_pipeline,
    list_rag_sources,
    search_disaster_knowledge,
)
from rag.pipeline import RAGAnswer


class _FakePipeline:
    def __init__(self, answer: RAGAnswer) -> None:
        self._answer = answer
        # Fake an in-memory vectorstore for list_rag_sources.
        self.vectorstore = self  # use self.get() below

    async def answer(self, question: str, k: int = 5) -> RAGAnswer:
        return self._answer

    def get(self, include=None):
        return {
            "metadatas": [
                {"source": "doc_flood.md"},
                {"source": "doc_earthquake.md"},
                {"source": "doc_flood.md"},  # duplicate — should dedupe
            ],
        }


@pytest.fixture(autouse=True)
def _patch_pipeline():
    fake = _FakePipeline(
        RAGAnswer(
            answer="Floods kill more people than other hazards [1].",
            citations=[
                {
                    "id": 1,
                    "source": "doc_flood.md",
                    "snippet": "Floods cause more deaths...",
                },
            ],
            reranked=False,
        )
    )
    _set_pipeline(fake)
    yield
    _set_pipeline(None)


async def test_search_returns_answer_and_citations():
    result = await search_disaster_knowledge(query="how do floods kill?")
    assert result["answer"].startswith("Floods kill")
    assert isinstance(result["citations"], list)
    assert result["citations"][0]["source"] == "doc_flood.md"
    assert result["reranked"] is False


async def test_search_result_is_json_serializable():
    result = await search_disaster_knowledge(query="floods")
    json.dumps(result)  # raises if any value is non-serialisable


async def test_search_rejects_empty_query():
    result = await search_disaster_knowledge(query="   ")
    assert "error" in result


async def test_list_sources_dedupes_and_sorts():
    sources = await list_rag_sources()
    assert sources == ["doc_earthquake.md", "doc_flood.md"]


def test_module_imports_without_side_effects():
    """Importing the server module must not require API keys or Chroma to exist."""
    assert hasattr(rag_server, "mcp")
    assert hasattr(rag_server, "search_disaster_knowledge")
