"""End-to-end tests for the RAG pipeline, using fakes for both LLM and embeddings.

The fake embedding is a deterministic bag-of-words hash so retrieval is
reproducible and verifiable: a query about 'floods' returns the flood doc
because their token-bucket vectors overlap.
"""

from __future__ import annotations

import hashlib

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

from rag.chunking import chunk_documents
from rag.generator import generate
from rag.ingest import ingest
from rag.loaders import load_documents
from rag.pipeline import RAGPipeline
from rag.retriever import retrieve
from rag.vectorstore import get_vectorstore


class DeterministicWordEmbedding(Embeddings):
    """256-dim bag-of-words embedding using stable md5 buckets.

    Produces vectors whose cosine similarity reflects token overlap — close
    enough for tests to verify the retriever returns the *right* document
    without needing a real embedding API.
    """

    DIM = 256

    def _bucket(self, word: str) -> int:
        return int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big") % self.DIM

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for raw in text.lower().split():
            word = "".join(c for c in raw if c.isalnum())
            if word:
                vec[self._bucket(word)] += 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_embeddings() -> DeterministicWordEmbedding:
    return DeterministicWordEmbedding()


@pytest.fixture
def chroma_dir(tmp_path):
    """Each test gets a clean Chroma directory."""
    return tmp_path / "chroma"


@pytest.fixture
def populated_store(docs_dir, fake_embeddings, chroma_dir):
    """Ingest the fixture markdowns into a fresh Chroma store and return it."""
    ingest(docs_dir, chroma_dir, embeddings=fake_embeddings, reset=True)
    return get_vectorstore(chroma_dir, fake_embeddings)


# ── Loader ────────────────────────────────────────────────────────────────────


def test_loader_skips_unsupported_files(docs_dir):
    docs = load_documents(docs_dir)
    sources = {d.metadata["source"] for d in docs}
    # Fixture dir contains the 3 markdowns + the disasters CSV — only the .md
    # files should be loaded.
    assert "doc_flood.md" in sources
    assert "doc_earthquake.md" in sources
    assert "doc_hurricane.md" in sources
    assert all(s.endswith(".md") for s in sources)


def test_loader_attaches_relative_source(docs_dir):
    docs = load_documents(docs_dir)
    for d in docs:
        # Source must be relative (no leading slash, no parent traversal).
        assert not d.metadata["source"].startswith("/")
        assert ".." not in d.metadata["source"]


# ── Chunking ──────────────────────────────────────────────────────────────────


def test_chunking_produces_smaller_pieces(docs_dir):
    docs = load_documents(docs_dir)
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= len(docs)  # at least one chunk per doc
    assert all(len(c.page_content) <= 220 for c in chunks)  # 200 + small splitter slack
    # Source metadata must propagate into chunks.
    assert all("source" in c.metadata for c in chunks)


# ── Ingestion ─────────────────────────────────────────────────────────────────


def test_ingest_reports_counts(docs_dir, fake_embeddings, chroma_dir):
    report = ingest(docs_dir, chroma_dir, embeddings=fake_embeddings, reset=True)
    assert report.documents == 3
    assert report.chunks >= 3


def test_ingest_is_idempotent(docs_dir, fake_embeddings, chroma_dir):
    """Running ingest twice with reset=True must not double the chunk count."""
    first = ingest(docs_dir, chroma_dir, embeddings=fake_embeddings, reset=True)
    second = ingest(docs_dir, chroma_dir, embeddings=fake_embeddings, reset=True)
    store = get_vectorstore(chroma_dir, fake_embeddings)
    assert store._collection.count() == second.chunks  # noqa: SLF001
    assert first.chunks == second.chunks


# ── Retriever ─────────────────────────────────────────────────────────────────


def test_retriever_returns_topical_doc_for_flood_query(populated_store):
    result = retrieve(
        populated_store, "How do early warning systems mitigate floods?", k=3
    )
    sources = [d.metadata["source"] for d in result.documents]
    # The flood doc must rank in the top results — bag-of-words overlap is dominant.
    assert "doc_flood.md" in sources
    assert result.reranked is False  # no Cohere key in tests


def test_retriever_returns_topical_doc_for_earthquake_query(populated_store):
    result = retrieve(populated_store, "Why do earthquakes kill so many people?", k=3)
    sources = [d.metadata["source"] for d in result.documents]
    assert "doc_earthquake.md" in sources


def test_retriever_handles_empty_store(fake_embeddings, chroma_dir):
    empty = get_vectorstore(chroma_dir, fake_embeddings)
    result = retrieve(empty, "anything", k=3)
    assert result.documents == []


# ── Generator ─────────────────────────────────────────────────────────────────


async def test_generator_builds_numbered_context_and_citations():
    fake_llm = FakeListChatModel(
        responses=["Coastal flooding is mitigated by early warnings [1]."]
    )
    docs = load_documents
    # Build minimal documents inline rather than re-loading from disk.
    from langchain_core.documents import Document

    docs = [
        Document(
            page_content="Flood risk is reduced by early warning systems.",
            metadata={"source": "doc_flood.md"},
        ),
        Document(
            page_content="Earthquake mortality stems from building collapse.",
            metadata={"source": "doc_earthquake.md"},
        ),
    ]
    result = await generate(fake_llm, "How do we reduce flood risk?", docs)

    assert "[1]" in result.answer
    assert len(result.citations) == 2
    assert result.citations[0].id == 1
    assert result.citations[0].source == "doc_flood.md"


async def test_generator_returns_no_citations_when_no_docs():
    fake_llm = FakeListChatModel(responses=["unused"])
    result = await generate(fake_llm, "anything", [])
    assert result.citations == []
    # Should NOT have invoked the LLM at all — answer is a fixed fallback.
    assert "don't have" in result.answer.lower() or "no" in result.answer.lower()


async def test_generator_invokes_llm_with_question_and_context():
    """Smoke test that the LLM input includes both the question and numbered passages."""
    captured: list = []

    class CapturingLLM(FakeListChatModel):
        async def ainvoke(self, input, config=None, **kwargs):  # noqa: A002
            captured.append(input)
            return await super().ainvoke(input, config=config, **kwargs)

    fake_llm = CapturingLLM(responses=["sure"])
    from langchain_core.documents import Document

    docs = [
        Document(page_content="passage A about floods", metadata={"source": "a.md"})
    ]
    await generate(fake_llm, "Tell me about floods", docs)

    assert captured, "LLM was not invoked"
    user_msg = next(m for m in captured[0] if isinstance(m, HumanMessage))
    assert "Tell me about floods" in user_msg.content
    assert "[1]" in user_msg.content
    assert "passage A about floods" in user_msg.content


# ── Pipeline (end-to-end with fakes) ──────────────────────────────────────────


async def test_pipeline_returns_answer_and_citations(populated_store):
    fake_llm = FakeListChatModel(
        responses=["Levees and warnings reduce flood deaths [1][2]."]
    )
    pipeline = RAGPipeline(vectorstore=populated_store, llm=fake_llm)

    answer = await pipeline.answer("How do we mitigate flood losses?", k=3)
    payload = answer.to_dict()

    assert isinstance(payload["answer"], str)
    assert payload["answer"]  # non-empty
    assert len(payload["citations"]) >= 1
    # Citation dicts must be JSON-serializable (no dataclass leaks).
    import json

    json.dumps(payload)
