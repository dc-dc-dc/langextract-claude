#!/usr/bin/env bash
set -euo pipefail

# ── Integration test for langextract-claude ──
# Installs the library in a temp venv, creates a sample text file,
# writes a Python script that uses langextract-claude, and runs it.
#
# Requirements:
#   - uv (https://docs.astral.sh/uv/)
#   - ANTHROPIC_API_KEY env var

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "==> Working directory: $WORK_DIR"

# ── Preflight checks ──────────────────────────────────────────────
for cmd in uv pkg; do
  if ! command -v "$cmd" &>/dev/null; then
    echo "ERROR: $cmd is not installed." >&2
    exit 1
  fi
done

if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "ERROR: ANTHROPIC_API_KEY environment variable is not set." >&2
  exit 1
fi

# ── Build and install the package ─────────────────────────────────
echo "==> Building langextract-claude..."
(cd "$SCRIPT_DIR" && pkg install && pkg build)

# ── Create sample text file ──────────────────────────────────────
cat > "$WORK_DIR/sample.txt" <<'SAMPLE'
Anthropic was founded in 2021 by Dario Amodei and Daniela Amodei, along with
several other former members of OpenAI. The company is headquartered in San
Francisco, California. Anthropic's primary product is Claude, a family of large
language models. In 2024 the company raised a $2 billion investment round led by
Menlo Ventures, bringing its valuation to $18 billion.
SAMPLE

echo "==> Sample text file created at $WORK_DIR/sample.txt"

# ── Create the Python extraction script ──────────────────────────
cat > "$WORK_DIR/run_extraction.py" <<'PYEOF'
"""Integration test: extract structured data from a text file using langextract-claude."""

import sys
from pathlib import Path

# Register the claude/ provider
import langextract_claude  # noqa: F401

import langextract as lx
from langextract.core.data import ExampleData, Extraction

def main():
    text_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sample.txt")
    text = text_path.read_text()

    print(f"--- Input text ({len(text)} chars) ---")
    print(text)
    print()

    # Provide at least one example so langextract knows the extraction schema
    examples = [
        ExampleData(
            text="Google was founded in 1998 by Larry Page and Sergey Brin in Menlo Park.",
            extractions=[
                Extraction(extraction_class="company", extraction_text="Google"),
                Extraction(extraction_class="founder", extraction_text="Larry Page"),
                Extraction(extraction_class="founder", extraction_text="Sergey Brin"),
                Extraction(extraction_class="headquarters", extraction_text="Menlo Park"),
            ],
        ),
    ]

    # Run extraction
    result = lx.extract(
        text,
        prompt_description="Extract company names, founders, headquarters cities, "
                           "products, and financial figures mentioned in the text.",
        examples=examples,
        model_id="claude/claude-sonnet-4-5-20250929",
        show_progress=False,
    )

    # result can be a single AnnotatedDocument or a list
    docs = result if isinstance(result, list) else [result]

    print("--- Extraction results ---")
    for doc in docs:
        for ext in doc.extractions or []:
            print(f"  [{ext.extraction_class}] {ext.extraction_text}")

    print()
    print("Integration test PASSED.")

if __name__ == "__main__":
    main()
PYEOF

echo "==> Python script created at $WORK_DIR/run_extraction.py"

# ── Run the extraction ───────────────────────────────────────────
echo "==> Running extraction..."
(cd "$SCRIPT_DIR" && uv run python "$WORK_DIR/run_extraction.py" "$WORK_DIR/sample.txt")
