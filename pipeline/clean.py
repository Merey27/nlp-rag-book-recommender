"""
Step B — Clean extracted text.

Reads raw text from `artifacts/text_raw/` and writes cleaned text to
`artifacts/text_clean/{book_id}.txt`.

Cleaning rules (minimal):
    - Fix hyphen line breaks (e.g., "эффектив-\\nность" → "эффективность")
    - Reduce noisy headers/footers if repeated
    - Normalize excessive newlines

Usage:
    python -m pipeline.clean                  # all available raw texts
    python -m pipeline.clean --books 001 005  # specific book IDs
"""

import argparse
import logging
import re
import sys
from collections import Counter

from pipeline.config import TEXT_RAW_DIR, TEXT_CLEAN_DIR, ensure_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def fix_hyphen_breaks(text: str) -> str:
    """
    Join words split across lines with a hyphen.
    E.g., "эффектив-\nность" → "эффективность"
    """
    # Cyrillic word hyphenation at line break
    text = re.sub(r"([а-яёА-ЯЁa-zA-Z])-\s*\n\s*([а-яёА-ЯЁa-zA-Z])", r"\1\2", text)
    return text


def remove_repeated_headers_footers(text: str, threshold: int = 3) -> str:
    """
    Detect and remove lines that appear > `threshold` times
    (likely headers, footers, or page numbers).
    """
    lines = text.split("\n")
    line_counts = Counter(line.strip() for line in lines if line.strip())

    repeated = {
        line for line, count in line_counts.items()
        if count >= threshold and len(line) < 100
    }

    if repeated:
        logger.info("  Removing %d repeated header/footer patterns", len(repeated))

    cleaned_lines = [
        line for line in lines
        if line.strip() not in repeated
    ]
    return "\n".join(cleaned_lines)


def normalize_whitespace(text: str) -> str:
    """Reduce runs of 3+ newlines to 2; strip trailing spaces on lines."""
    # Strip trailing spaces per line
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Apply all cleaning steps in order."""
    text = fix_hyphen_breaks(text)
    text = remove_repeated_headers_footers(text)
    text = normalize_whitespace(text)
    return text


def run(book_ids: list[str] | None = None):
    """
    Clean raw text files. If book_ids is None, process all files
    found in text_raw/.
    """
    ensure_dirs()

    raw_files = sorted(TEXT_RAW_DIR.glob("*.txt"))
    if book_ids:
        raw_files = [f for f in raw_files if f.stem in book_ids]

    if not raw_files:
        logger.error("No raw text files found to clean.")
        sys.exit(1)

    logger.info("Cleaning %d file(s)...", len(raw_files))

    for raw_path in raw_files:
        book_id = raw_path.stem
        logger.info("🧹 [%s] Cleaning...", book_id)

        raw_text = raw_path.read_text(encoding="utf-8")
        clean = clean_text(raw_text)

        # Stats
        raw_words = len(raw_text.split())
        clean_words = len(clean.split())
        reduction = (1 - clean_words / max(raw_words, 1)) * 100

        output_path = TEXT_CLEAN_DIR / f"{book_id}.txt"
        output_path.write_text(clean, encoding="utf-8")

        logger.info(
            "  ✅ %d → %d words (%.1f%% reduction) -> %s",
            raw_words, clean_words, reduction, output_path.name,
        )

    logger.info("Done.")


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean raw extracted text")
    parser.add_argument(
        "--books",
        nargs="*",
        help="Book IDs to process (e.g. 001 005). Omit for all.",
    )
    args = parser.parse_args()
    run(args.books)
