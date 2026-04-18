"""Answer generation with inline [n] citations."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

_SYSTEM = SystemMessage(
    content="""You are a research assistant for natural-disaster knowledge.

Answer the user's question using ONLY the numbered context passages below.
- Cite supporting passages inline using their bracketed number, e.g. [1], [2].
- If multiple passages support a claim, cite all of them: [1][3].
- If the passages do not contain the answer, say so explicitly — do not fabricate.
- Keep the answer concise (1-3 short paragraphs) unless the user asks for more depth."""
)


@dataclass
class Citation:
    id: int
    source: str
    snippet: str


@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation]


def _format_context(docs: list[Document]) -> tuple[str, list[Citation]]:
    blocks: list[str] = []
    citations: list[Citation] = []
    for i, doc in enumerate(docs, start=1):
        source = str(doc.metadata.get("source", "unknown"))
        snippet = doc.page_content.strip().replace("\n\n", "\n")
        blocks.append(f"[{i}] (source: {source})\n{snippet}")
        citations.append(Citation(id=i, source=source, snippet=snippet[:280]))
    return "\n\n".join(blocks), citations


async def generate(
    llm: BaseChatModel, question: str, docs: list[Document]
) -> GenerationResult:
    """Run the LLM on the question + numbered context and return answer + citations."""
    if not docs:
        return GenerationResult(
            answer="I don't have any indexed passages relevant to that question.",
            citations=[],
        )

    context, citations = _format_context(docs)
    user_msg = HumanMessage(content=f"Question: {question}\n\nContext:\n{context}")
    response = await llm.ainvoke([_SYSTEM, user_msg])
    answer = (
        response.content if isinstance(response.content, str) else str(response.content)
    )
    return GenerationResult(answer=answer, citations=citations)
