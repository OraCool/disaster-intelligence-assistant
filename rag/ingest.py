"""Ingestion entry point — chunk docs and upsert into the Chroma collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag.chunking import chunk_documents
from rag.loaders import load_documents
from rag.vectorstore import get_vectorstore


@dataclass
class IngestReport:
    documents: int
    chunks: int
    persist_dir: str


def ingest(
    docs_dir: Path | str,
    persist_dir: Path | str,
    embeddings: Embeddings,
    *,
    reset: bool = True,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> IngestReport:
    """Chunk every supported file under ``docs_dir`` and upsert into Chroma.

    ``reset=True`` drops the existing collection so re-ingestion is idempotent
    rather than appending duplicate chunks.
    """
    docs_dir = Path(docs_dir)
    persist_dir = Path(persist_dir)

    documents = load_documents(docs_dir)
    chunks = chunk_documents(
        documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    store: Chroma = get_vectorstore(persist_dir, embeddings)
    if reset:
        # Reset by deleting then re-instantiating — `delete_collection` invalidates the handle.
        try:
            store.delete_collection()
        except Exception:
            pass
        store = get_vectorstore(persist_dir, embeddings)

    if chunks:
        store.add_documents(chunks)

    return IngestReport(
        documents=len(documents),
        chunks=len(chunks),
        persist_dir=str(persist_dir),
    )
