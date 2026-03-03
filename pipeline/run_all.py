"""
Master pipeline runner — execute all offline pipeline steps sequentially.

Usage:
    python -m pipeline.run_all --books 001 005 025
    python -m pipeline.run_all --books 001 005 025 --skip-extract  # if text already extracted
"""

import argparse
import logging

from pipeline.config import ensure_dirs
from pipeline.extract import run as run_extract
from pipeline.clean import run as run_clean
from pipeline.chunk import run as run_chunk
from pipeline.summarize import run as run_summarize
from pipeline.index import build_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run full offline pipeline")
    parser.add_argument(
        "--books",
        nargs="+",
        required=True,
        help="Book IDs to process (e.g. 001 005 025)",
    )
    parser.add_argument("--skip-extract", action="store_true", help="Skip PDF extraction")
    parser.add_argument("--skip-clean", action="store_true", help="Skip text cleaning")
    parser.add_argument("--skip-chunk", action="store_true", help="Skip chunking")
    parser.add_argument("--skip-summarize", action="store_true", help="Skip summarization")
    parser.add_argument("--skip-index", action="store_true", help="Skip indexing")
    args = parser.parse_args()

    ensure_dirs()
    book_ids = args.books

    logger.info("🚀 Starting pipeline for books: %s", ", ".join(book_ids))
    logger.info("=" * 60)

    if not args.skip_extract:
        logger.info("═══ Step A: Extract text from PDFs ═══")
        run_extract(book_ids)

    if not args.skip_clean:
        logger.info("═══ Step B: Clean text ═══")
        run_clean(book_ids)

    if not args.skip_chunk:
        logger.info("═══ Step C: Chunk text ═══")
        run_chunk(book_ids)

    if not args.skip_summarize:
        logger.info("═══ Steps D-F: Summarize (micro → section → bookcard) ═══")
        run_summarize("all", book_ids)

    if not args.skip_index:
        logger.info("═══ Step G: Build FAISS index ═══")
        build_index()

    logger.info("=" * 60)
    logger.info("✅ Pipeline complete!")


if __name__ == "__main__":
    main()
