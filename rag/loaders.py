"""Document loaders for the RAG corpus.

Supports markdown (.md), plain text (.txt), and PDF (.pdf). Each loaded
``Document`` carries a ``source`` metadata field set to the relative path
inside ``data/docs/`` so citations remain stable across machines.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    # Local import keeps pypdf optional for environments that only ship .md docs.
    from pypdf import PdfReader  # noqa: PLC0415

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


_LOADERS = {
    ".md": _load_text,
    ".markdown": _load_text,
    ".txt": _load_text,
    ".pdf": _load_pdf,
}


def load_documents(docs_dir: Path) -> list[Document]:
    """Walk ``docs_dir`` recursively and return one Document per supported file.

    Files with unsupported extensions are silently skipped — the directory
    can hold unrelated assets without breaking ingestion.
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"docs_dir does not exist: {docs_dir}")

    documents: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        loader = _LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        text = loader(path).strip()
        if not text:
            continue
        relative = path.relative_to(docs_dir).as_posix()
        documents.append(Document(page_content=text, metadata={"source": relative}))
    return documents
