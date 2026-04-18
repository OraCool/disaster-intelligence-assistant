#!/usr/bin/env bash
set -euo pipefail

echo "=== Disaster Intelligence Assistant — Setup ==="

# Require uv (https://docs.astral.sh/uv/)
if ! command -v uv >/dev/null 2>&1; then
  echo "✗ uv is not installed. Install with:"
  echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "  or: brew install uv"
  exit 1
fi

# Sync .venv from uv.lock (creates .venv/ if missing, installs dev group too)
uv sync
echo "✓ .venv synced from uv.lock"

# Copy .env if missing
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "⚠  Created .env from .env.example — add your keys before running."
else
  echo "✓ .env exists"
fi

echo ""
echo "Setup complete. Next steps:"
echo "  1. Edit .env (ANTHROPIC_API_KEY / OPENAI_API_KEY, plus KAGGLE_USERNAME/KAGGLE_KEY)"
echo "  2. uv run python scripts/download_data.py     # downloads the Kaggle CSV"
echo "  3. uv run python -m scripts.ingest_docs        # builds the RAG index"
echo "  4. uv run streamlit run app.py"
