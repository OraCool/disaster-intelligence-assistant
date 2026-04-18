"""Persistent ChromaDB factory.

The vector store lives at ``data/chroma/`` (gitignored) and is shared across
all components: ingestion writes to it, the RAG MCP server reads from it.
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

DEFAULT_COLLECTION = "disasters"


def get_vectorstore(
    persist_dir: Path | str,
    embeddings: Embeddings,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    """Return a Chroma store backed by ``persist_dir``. Creates the directory if needed."""
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
