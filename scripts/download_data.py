"""Download the Kaggle natural-disasters CSV via kagglehub.

Defaults to ``brsdincer/all-natural-disasters-19002021-eosdis``. Override with
``--dataset OWNER/NAME``.

Writes the resolved CSV path into ``data/csv/active.txt`` so the disaster MCP
server can find whichever filename Kaggle ships (the dataset's filename has
changed across snapshots).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

DEFAULT_DATASET = "brsdincer/all-natural-disasters-19002021-eosdis"


def _credentials_present() -> bool:
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def _pick_csv(downloaded_dir: Path) -> Path:
    """Pick the most plausible CSV from the downloaded snapshot.

    EOSDIS snapshots typically ship one master CSV; if multiple are present,
    pick the largest by size — that's almost always the full dataset.
    """
    csvs = sorted(downloaded_dir.rglob("*.csv"))
    if not csvs:
        raise RuntimeError(
            f"No CSV files found inside the downloaded dataset at {downloaded_dir}"
        )
    return max(csvs, key=lambda p: p.stat().st_size)


def main() -> int:
    from dotenv import load_dotenv  # noqa: PLC0415

    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET, help="kaggle owner/name slug"
    )
    args = parser.parse_args()

    if not _credentials_present():
        print(
            "ERROR: Kaggle credentials are missing.\n"
            "Set KAGGLE_USERNAME and KAGGLE_KEY in .env, or place kaggle.json at "
            "~/.kaggle/kaggle.json (chmod 600).\n"
            "Get a token from: https://www.kaggle.com/settings → 'Create New API Token'.",
            file=sys.stderr,
        )
        return 1

    try:
        import kagglehub  # noqa: PLC0415
    except ImportError:
        print(
            "ERROR: kagglehub is not installed. Run `pip install -r requirements.txt`.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloading dataset: {args.dataset}")
    download_path = Path(kagglehub.dataset_download(args.dataset))
    print(f"  ⤷ kagglehub stored snapshot at: {download_path}")

    src = _pick_csv(download_path)
    print(f"  ⤷ selected CSV: {src.name} ({src.stat().st_size // 1024} KB)")

    project_root = Path(__file__).resolve().parents[1]
    target_dir = project_root / "data" / "csv"
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / src.name
    shutil.copy2(src, dest)

    pointer = target_dir / "active.txt"
    pointer.write_text(str(dest), encoding="utf-8")

    print(f"\n✓ CSV ready at: {dest}")
    print(f"✓ Pointer written: {pointer}")
    print("\nNext: uv run python -m scripts.ingest_docs    # build the RAG index")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
