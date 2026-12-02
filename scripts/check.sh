#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

echo "=== Running ruff ==="
"$PYTHON" -m ruff check src tests

echo "=== Running mypy ==="
"$PYTHON" -m mypy src tests

echo "=== Running pytest ==="
"$PYTHON" -m pytest

echo "=== All checks passed ==="
