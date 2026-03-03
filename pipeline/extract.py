"""
Step A — Extract raw text from PDFs.

Reads PDF files from `local_pdfs/` and writes plain text to
`artifacts/text_raw/{book_id}.txt`.

Usage:
    python -m pipeline.extract                  # all books in registry
    python -m pipeline.extract --books 1 5  # specific book IDs
"""

import argparse
import logging
import sys
import unicodedata

import pandas as pd
from pypdf import PdfReader

from pipeline.config import (
    BOOKS_REGISTRY,
    LOCAL_PDFS_DIR,
    TEXT_RAW_DIR,
    ensure_dirs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path) -> str:
    """Extract text from a single PDF using pypdf."""
    reader = PdfReader(str(pdf_path))
    pages_text = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages_text.append(text)
        else:
            logger.warning("  Page %d: no text extracted (might be scanned)", i + 1)
    return "\n\n".join(pages_text)


def run(book_ids: list[str] | None = None):
    """
    Extract text for requested book IDs (or all books in the registry).
    """
    ensure_dirs()

    registry = pd.read_csv(BOOKS_REGISTRY)
    if book_ids:
        registry = registry[registry["book_id"].astype(str).isin(book_ids)]

    if registry.empty:
        logger.error("No books matched the requested IDs.")
        sys.exit(1)

    logger.info("Extracting text for %d book(s)...", len(registry))

    for _, row in registry.iterrows():
        book_id = str(row["book_id"])
        file_name = row["file_name"]
        title = row["title"]
        # macOS stores filenames as NFD — normalize to match
        file_name_nfd = unicodedata.normalize("NFD", file_name)
        pdf_path = LOCAL_PDFS_DIR / file_name_nfd

        logger.info("📖 [%s] %s", book_id, title)

        if not pdf_path.exists():
            logger.warning("  ⚠️  PDF not found: %s — skipping", pdf_path)
            continue

        text = extract_text_from_pdf(pdf_path)

        # ── Quality gate ──────────────────────────────────────────────
        word_count = len(text.split())
        if word_count < 100:
            logger.warning(
                "  ⚠️  Very short text (%d words) — possible extraction issue", word_count
            )

        # Check for encoding issues (excessive non-Cyrillic chars)
        cyrillic_count = sum(1 for c in text if "\u0400" <= c <= "\u04ff")
        total_alpha = sum(1 for c in text if c.isalpha())
        if total_alpha > 0:
            cyrillic_ratio = cyrillic_count / total_alpha
            if cyrillic_ratio < 0.3:
                logger.warning(
                    "  ⚠️  Low Cyrillic ratio (%.1f%%) — possible encoding issue",
                    cyrillic_ratio * 100,
                )

        # ── Write output ──────────────────────────────────────────────
        output_path = TEXT_RAW_DIR / f"{book_id}.txt"
        output_path.write_text(text, encoding="utf-8")
        logger.info("  ✅ %d words -> %s", word_count, output_path.name)

    logger.info("Done.")


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from PDFs")
    parser.add_argument(
        "--books",
        nargs="*",
        help="Book IDs to process (e.g. 001 005). Omit for all.",
    )
    args = parser.parse_args()
    run(args.books)
