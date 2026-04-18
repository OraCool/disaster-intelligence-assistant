"""CLI: ingest data/docs/ into the persistent Chroma collection."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import CHROMA_DIR, DOCS_DIR, get_embeddings  # noqa: E402
from rag.ingest import ingest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Append rather than rebuild the collection",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    args = parser.parse_args()

    # LLM_PROVIDER=openai requires OPENAI_API_KEY (used for text-embedding-3-small).
    # LLM_PROVIDER=anthropic uses a local ONNX model — no API key needed.
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY is required when LLM_PROVIDER=openai. Set it in .env.",
            file=sys.stderr,
        )
        return 1

    if not args.docs_dir.exists():
        print(f"ERROR: docs dir not found: {args.docs_dir}", file=sys.stderr)
        return 1

    report = ingest(
        docs_dir=args.docs_dir,
        persist_dir=args.chroma_dir,
        embeddings=get_embeddings(),
        reset=not args.no_reset,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"✓ Ingested {report.documents} documents → {report.chunks} chunks")
    print(f"✓ Persisted at: {report.persist_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
