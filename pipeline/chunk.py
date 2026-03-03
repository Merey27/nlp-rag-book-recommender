"""
Step C — Chunk cleaned text.

Splits cleaned text into overlapping chunks of ~1000 words with ~120-word overlap.
Output: `artifacts/chunks/{book_id}.jsonl`

Usage:
    python -m pipeline.chunk                  # all available cleaned texts
    python -m pipeline.chunk --books 001 005  # specific book IDs
"""

import argparse
import json
import logging
import sys

from pipeline.config import (
    TEXT_CLEAN_DIR,
    CHUNKS_DIR,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
    ensure_dirs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[dict]:
    """
    Split text into overlapping word-based chunks.

    Returns a list of dicts: {"chunk_id": "chunk_001", "text": "..."}
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunk_id = f"chunk_{len(chunks) + 1:03d}"
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "word_count": len(chunk_words),
            "start_word_idx": start,
        })

        # Advance by (chunk_size - overlap)
        step = chunk_size - overlap
        if step <= 0:
            step = chunk_size  # safety: avoid infinite loop
        start += step

    return chunks


def run(book_ids: list[str] | None = None):
    """
    Chunk all cleaned text files (or specific book IDs).
    """
    ensure_dirs()

    clean_files = sorted(TEXT_CLEAN_DIR.glob("*.txt"))
    if book_ids:
        clean_files = [f for f in clean_files if f.stem in book_ids]

    if not clean_files:
        logger.error("No cleaned text files found to chunk.")
        sys.exit(1)

    logger.info("Chunking %d file(s)...", len(clean_files))

    for text_path in clean_files:
        book_id = text_path.stem
        logger.info("✂️  [%s] Chunking...", book_id)

        text = text_path.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        # Write JSONL
        output_path = CHUNKS_DIR / f"{book_id}.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        logger.info("  ✅ %d chunks -> %s", len(chunks), output_path.name)

    logger.info("Done.")


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk cleaned text")
    parser.add_argument(
        "--books",
        nargs="*",
        help="Book IDs to process (e.g. 001 005). Omit for all.",
    )
    args = parser.parse_args()
    run(args.books)
