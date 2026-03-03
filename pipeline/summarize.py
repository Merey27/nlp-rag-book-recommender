"""
Steps D-F — Hierarchical summarization pipeline.

    D: Micro-summaries (per chunk)
    E: Section summaries (grouped micro-summaries)
    F: BookCards (per book)

Requires an LLM client. Supports Google Gemini (default) and OpenAI.

Usage:
    python -m pipeline.summarize --step micro  --books 001 005
    python -m pipeline.summarize --step section --books 001
    python -m pipeline.summarize --step bookcard --books 001
    python -m pipeline.summarize --step all --books 001 005 025
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from pipeline.config import (
    BOOKS_REGISTRY,
    CHUNKS_DIR,
    MICRO_SUMMARIES_DIR,
    SECTION_SUMMARIES_DIR,
    BOOKCARDS_PATH,
    PROMPTS_DIR,
    MICRO_SUMMARIES_PER_SECTION,
    ensure_dirs,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── LLM client ───────────────────────────────────────────────────────

def _get_llm_client():
    """
    Returns a callable: llm(prompt: str) -> str.
    Tries Google Gemini first, then OpenAI.
    """
    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if gemini_key:
        import google.generativeai as genai

        genai.configure(api_key=gemini_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        def call_gemini(prompt: str) -> str:
            response = model.generate_content(prompt)
            return response.text

        logger.info("Using Google Gemini (gemini-2.0-flash)")
        return call_gemini

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        from openai import OpenAI

        client = OpenAI(api_key=openai_key)

        def call_openai(prompt: str) -> str:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return response.choices[0].message.content

        logger.info("Using OpenAI (gpt-4o-mini)")
        return call_openai

    logger.error(
        "No LLM API key found. Set GOOGLE_API_KEY or OPENAI_API_KEY in .env"
    )
    sys.exit(1)


def _parse_json_from_llm(text: str) -> dict | list:
    """Extract JSON from LLM response (may be wrapped in ```json ... ```)."""
    import re

    # Try to find JSON block
    match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1)

    return json.loads(text.strip())


# ── Step D: Micro-summaries ──────────────────────────────────────────

MAX_WORKERS = int(os.getenv("PIPELINE_WORKERS", "5"))  # override via env var


def _process_chunk(args: tuple) -> tuple[int, dict]:
    """Process a single chunk — runs in thread pool."""
    idx, chunk, prompt_template, llm = args
    prompt = prompt_template.replace("{chunk_text}", chunk["text"])
    try:
        response = llm(prompt)
        micro = _parse_json_from_llm(response)
        micro["chunk_id"] = chunk["chunk_id"]
        return idx, micro
    except Exception as e:
        logger.error("  ❌ Failed on %s: %s", chunk["chunk_id"], e)
        return idx, {
            "chunk_id": chunk["chunk_id"],
            "micro_summary": "",
            "keywords": [],
            "evidence_snippet": "",
            "skip": True,
            "error": str(e),
        }


def generate_micro_summaries(book_ids: list[str], llm):
    """Generate micro-summaries for each chunk — parallel across chunks."""
    prompt_template = (PROMPTS_DIR / "micro_summary.md").read_text(encoding="utf-8")

    for book_id in book_ids:
        chunks_path = CHUNKS_DIR / f"{book_id}.jsonl"
        if not chunks_path.exists():
            logger.warning("[%s] No chunks file found — skipping", book_id)
            continue

        logger.info("🔬 [%s] Generating micro-summaries (workers=%d)...", book_id, MAX_WORKERS)

        chunks = []
        with open(chunks_path, encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))

        # Parallel execution — preserves order via idx
        results_map: dict[int, dict] = {}
        args_list = [(i, chunk, prompt_template, llm) for i, chunk in enumerate(chunks)]

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_process_chunk, args): args[0] for args in args_list}
            done = 0
            for future in as_completed(futures):
                idx, micro = future.result()
                results_map[idx] = micro
                done += 1
                if done % 10 == 0 or done == len(chunks):
                    logger.info("  Progress: %d/%d chunks", done, len(chunks))

        # Re-sort by original chunk order
        results = [results_map[i] for i in range(len(chunks))]

        # Write output
        output_path = MICRO_SUMMARIES_DIR / f"{book_id}.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        non_skipped = [r for r in results if not r.get("skip", False)]
        logger.info(
            "  ✅ %d micro-summaries (%d skipped) -> %s",
            len(non_skipped),
            len(results) - len(non_skipped),
            output_path.name,
        )


# ── Step E: Section summaries ────────────────────────────────────────

def generate_section_summaries(book_ids: list[str], llm):
    """Group micro-summaries into sections and generate section summaries."""
    prompt_template = (PROMPTS_DIR / "section_summary.md").read_text(encoding="utf-8")

    for book_id in book_ids:
        micro_path = MICRO_SUMMARIES_DIR / f"{book_id}.jsonl"
        if not micro_path.exists():
            logger.warning("[%s] No micro-summaries found — skipping", book_id)
            continue

        logger.info("📑 [%s] Generating section summaries...", book_id)

        # Read micro-summaries (exclude skipped)
        micros = []
        with open(micro_path, encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                if not m.get("skip", False):
                    micros.append(m)

        # Group into sections
        group_size = MICRO_SUMMARIES_PER_SECTION
        sections = []
        for i in range(0, len(micros), group_size):
            group = micros[i : i + group_size]
            section_num = len(sections) + 1

            logger.info(
                "  Section %d (%d micro-summaries)...", section_num, len(group)
            )

            # Format micro-summaries for prompt
            micro_text = json.dumps(group, ensure_ascii=False, indent=2)
            prompt = prompt_template.replace("{micro_summaries}", micro_text)

            try:
                response = llm(prompt)
                section = _parse_json_from_llm(response)
                section["section_id"] = f"section_{section_num:02d}"
                section["source_chunk_ids"] = [m["chunk_id"] for m in group]
                sections.append(section)
            except Exception as e:
                logger.error("  ❌ Failed on section %d: %s", section_num, e)
                sections.append({
                    "section_id": f"section_{section_num:02d}",
                    "section_summary": "",
                    "key_points": [],
                    "keywords": [],
                    "source_chunk_ids": [m["chunk_id"] for m in group],
                    "error": str(e),
                })

        # Write output
        output_path = SECTION_SUMMARIES_DIR / f"{book_id}.json"
        output_path.write_text(
            json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        logger.info("  ✅ %d sections -> %s", len(sections), output_path.name)


# ── Step F: BookCards ────────────────────────────────────────────────

def generate_bookcards(book_ids: list[str], llm):
    """Generate final BookCard for each book from section summaries."""
    prompt_template = (PROMPTS_DIR / "bookcard.md").read_text(encoding="utf-8")
    registry = pd.read_csv(BOOKS_REGISTRY)

    # Load existing bookcards if any
    existing_cards = []
    if BOOKCARDS_PATH.exists():
        existing_cards = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))

    existing_ids = {c["book_id"] for c in existing_cards}

    for book_id in book_ids:
        sections_path = SECTION_SUMMARIES_DIR / f"{book_id}.json"
        if not sections_path.exists():
            logger.warning("[%s] No section summaries found — skipping", book_id)
            continue

        # Get metadata from registry
        row = registry[registry["book_id"].astype(str) == book_id]
        if row.empty:
            logger.warning("[%s] Not found in registry — skipping", book_id)
            continue

        row = row.iloc[0]
        title = row["title"]
        author = row["author"]
        genre = row["genre"]

        logger.info("📇 [%s] Generating BookCard for '%s'...", book_id, title)

        sections = json.loads(sections_path.read_text(encoding="utf-8"))
        sections_text = json.dumps(sections, ensure_ascii=False, indent=2)

        prompt = (
            prompt_template
            .replace("{title}", title)
            .replace("{author}", author)
            .replace("{genre}", genre)
            .replace("{book_id}", book_id)
            .replace("{section_summaries}", sections_text)
        )

        try:
            response = llm(prompt)
            bookcard = _parse_json_from_llm(response)

            # Ensure required fields
            bookcard["book_id"] = book_id
            bookcard["title"] = title
            bookcard["author"] = author
            bookcard["genre"] = genre

            # Update or add
            if book_id in existing_ids:
                existing_cards = [
                    bookcard if c["book_id"] == book_id else c
                    for c in existing_cards
                ]
            else:
                existing_cards.append(bookcard)

            logger.info("  ✅ BookCard generated for '%s'", title)

        except Exception as e:
            logger.error("  ❌ Failed for '%s': %s", title, e)

    # Write all bookcards
    BOOKCARDS_PATH.write_text(
        json.dumps(existing_cards, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("📦 Saved %d BookCard(s) -> %s", len(existing_cards), BOOKCARDS_PATH.name)


# ── Main CLI ─────────────────────────────────────────────────────────

def run(step: str, book_ids: list[str]):
    ensure_dirs()
    llm = _get_llm_client()

    steps = {
        "micro": generate_micro_summaries,
        "section": generate_section_summaries,
        "bookcard": generate_bookcards,
    }

    if step == "all":
        for step_name, fn in steps.items():
            logger.info("═══ Running step: %s ═══", step_name)
            fn(book_ids, llm)
    elif step in steps:
        steps[step](book_ids, llm)
    else:
        logger.error("Unknown step: %s. Choose from: %s", step, list(steps.keys()))
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hierarchical summarization")
    parser.add_argument(
        "--step",
        required=True,
        choices=["micro", "section", "bookcard", "all"],
        help="Which summarization step to run",
    )
    parser.add_argument(
        "--books",
        nargs="+",
        required=True,
        help="Book IDs to process (e.g. 001 005 025)",
    )
    args = parser.parse_args()
    run(args.step, args.books)
