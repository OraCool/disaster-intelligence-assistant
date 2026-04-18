"""Pytest config: add project root to sys.path so 'from rag.x import y' resolves."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Hermetic env: tests must not depend on the developer's .env / shell.
# `uv run` auto-loads .env, AND config.py imports trigger load_dotenv() again.
# Setting empty strings (instead of popping) wins both rounds:
#   - load_dotenv(override=False) sees the key as set and skips it.
#   - `os.getenv(k)` still returns "" which is falsy in the production branches.
for _k in ("COHERE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ[_k] = ""


import pytest  # noqa: E402


@pytest.fixture
def fixtures_dir() -> Path:
    """Path to tests/fixtures/ — sample CSV + markdown docs live there."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def mini_csv_path(fixtures_dir: Path) -> Path:
    """Path to the 20-row synthetic disasters CSV bundled for unit tests."""
    return fixtures_dir / "mini_disasters.csv"


@pytest.fixture
def docs_dir(fixtures_dir: Path) -> Path:
    """Directory of fixture markdown documents used by RAG tests."""
    return fixtures_dir
