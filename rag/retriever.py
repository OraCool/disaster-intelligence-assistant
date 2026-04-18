"""Two-stage retrieval: vector similarity → optional Cohere rerank.

Stage 1 fetches a wide candidate set (k=20). Stage 2, when COHERE_API_KEY is
set, rescores with a cross-encoder and keeps the top 5. Without a Cohere key,
we simply slice to top 5 — the rest of the pipeline doesn't care which path ran.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document

CANDIDATE_K = 20
RERANK_TOP_N = 5


@dataclass
class RetrievalResult:
    documents: list[Document]
    reranked: bool


def retrieve(vectorstore: Chroma, query: str, k: int = RERANK_TOP_N) -> RetrievalResult:
    """Run two-stage retrieval and return the final ``k`` documents."""
    candidates = vectorstore.similarity_search(query, k=CANDIDATE_K)
    if not candidates:
        return RetrievalResult(documents=[], reranked=False)

    if os.getenv("COHERE_API_KEY"):
        try:
            return RetrievalResult(
                documents=_rerank(query, candidates, k), reranked=True
            )
        except Exception:
            # Fall back silently to similarity-only if Cohere is misconfigured.
            pass

    return RetrievalResult(documents=candidates[:k], reranked=False)


def _rerank(query: str, candidates: list[Document], k: int) -> list[Document]:
    """Cross-encoder rerank via the Cohere SDK. Imported lazily to keep it optional."""
    import cohere  # noqa: PLC0415

    client = cohere.Client(os.environ["COHERE_API_KEY"])
    response = client.rerank(
        query=query,
        documents=[d.page_content for d in candidates],
        top_n=min(k, len(candidates)),
        model="rerank-english-v3.0",
    )
    return [candidates[r.index] for r in response.results]
