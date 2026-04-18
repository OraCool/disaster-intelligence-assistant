"""RAGPipeline — orchestrates retrieval + generation.

Stateless and dependency-injected. The MCP server, scripts, and tests all
construct one with whatever vectorstore + llm they want; nothing is read from
globals at call time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel

from rag.generator import GenerationResult, generate
from rag.retriever import RetrievalResult, retrieve


@dataclass
class RAGAnswer:
    answer: str
    citations: list[dict]
    reranked: bool

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "reranked": self.reranked,
        }


class RAGPipeline:
    """Stateless RAG orchestrator. Swap pieces out by passing different deps."""

    def __init__(self, vectorstore: Chroma, llm: BaseChatModel) -> None:
        self.vectorstore = vectorstore
        self.llm = llm

    async def answer(self, question: str, k: int = 5) -> RAGAnswer:
        retrieval: RetrievalResult = retrieve(self.vectorstore, question, k=k)
        generation: GenerationResult = await generate(
            self.llm, question, retrieval.documents
        )
        return RAGAnswer(
            answer=generation.answer,
            citations=[asdict(c) for c in generation.citations],
            reranked=retrieval.reranked,
        )
