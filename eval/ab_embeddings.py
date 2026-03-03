"""
A/B test: MiniLM vs multilingual-e5-large on the 40 eval queries.

Usage:
    python -m eval.ab_embeddings
"""

import json
import logging
import ast
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BOOKCARDS_PATH = Path("artifacts/bookcards.json")
QUERIES_PATH   = Path("eval/queries.csv")

# ── Models to compare ────────────────────────────────────────────────
MODELS = {
    "MiniLM": {
        "name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "query_prefix":   "",
        "passage_prefix": "",
    },
    "E5-large": {
        "name": "intfloat/multilingual-e5-large",
        "query_prefix":   "query: ",
        "passage_prefix": "passage: ",
    },
}

# ── Embedding text (same as pipeline/index.py) ───────────────────────
def build_embedding_text(card: dict, prefix: str = "") -> str:
    parts = []
    title  = card.get("title", "")
    author = card.get("author", "")
    genre  = card.get("genre", "")
    if title or author:
        parts.append(f"Книга: {title}. Автор: {author}. Жанр: {genre}.")

    for field in ("summary_short",):
        val = card.get(field, "")
        if val:
            parts.append(val)

    tags = card.get("tags", [])
    if tags:
        parts.append("Теги: " + ", ".join(tags))

    takeaways = card.get("key_takeaways", [])
    if takeaways:
        parts.append("Ключевые идеи: " + "; ".join(takeaways))

    audience = card.get("audience", "")
    if audience:
        parts.append("Для кого: " + audience)

    when_not = card.get("when_not_recommended", "")
    if when_not:
        if isinstance(when_not, list):
            when_not = "; ".join(when_not)
        parts.append("Не подойдёт если: " + when_not)

    text = "\n".join(parts)
    return prefix + text


# ── Metrics ──────────────────────────────────────────────────────────
def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    hits = len(set(retrieved[:k]) & set(gold))
    return hits / len(gold) if gold else 0.0


def mrr(retrieved: list[str], gold: list[str]) -> float:
    gold_set = set(gold)
    for rank, bid in enumerate(retrieved, start=1):
        if bid in gold_set:
            return 1.0 / rank
    return 0.0


# ── Build in-memory FAISS index for one model ────────────────────────
def build_index_for_model(bookcards: list[dict], model: SentenceTransformer, passage_prefix: str):
    texts    = [build_embedding_text(c, passage_prefix) for c in bookcards]
    book_ids = [c["book_id"] for c in bookcards]

    logger.info("  Encoding %d passages...", len(texts))
    embs = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embs = np.array(embs, dtype="float32")

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    return index, book_ids


# ── Evaluate one model ────────────────────────────────────────────────
def evaluate_model(
    queries_df: pd.DataFrame,
    bookcards: list[dict],
    model: SentenceTransformer,
    passage_prefix: str,
    query_prefix: str,
    top_k: int = 10,
) -> dict:
    index, book_ids = build_index_for_model(bookcards, model, passage_prefix)

    r5_scores, r10_scores, mrr_scores = [], [], []

    for _, row in queries_df.iterrows():
        query = query_prefix + row["query"]
        gold_raw = str(row["relevant_book_ids"])
        gold  = [g.strip() for g in gold_raw.split(",")]

        q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
        _, indices = index.search(q_emb, min(top_k, index.ntotal))
        retrieved = [book_ids[i] for i in indices[0] if i >= 0]

        r5_scores.append(recall_at_k(retrieved, gold, 5))
        r10_scores.append(recall_at_k(retrieved, gold, 10))
        mrr_scores.append(mrr(retrieved, gold))

    return {
        "Recall@5":  round(np.mean(r5_scores),  4),
        "Recall@10": round(np.mean(r10_scores), 4),
        "MRR":       round(np.mean(mrr_scores), 4),
        "n_queries": len(queries_df),
    }


# ── Main ──────────────────────────────────────────────────────────────
def main():
    bookcards  = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))
    queries_df = pd.read_csv(QUERIES_PATH)

    results = {}

    for label, cfg in MODELS.items():
        logger.info("\n══════════════════════════════════════")
        logger.info("  Model: %s (%s)", label, cfg["name"])
        logger.info("══════════════════════════════════════")

        model = SentenceTransformer(cfg["name"])
        metrics = evaluate_model(
            queries_df, bookcards, model,
            passage_prefix=cfg["passage_prefix"],
            query_prefix=cfg["query_prefix"],
        )
        results[label] = metrics
        logger.info("  %s", metrics)

    # ── Summary table ──────────────────────────────────────────────
    print("\n")
    print("=" * 52)
    print("  A/B RESULTS: Embedding Model Comparison")
    print("=" * 52)
    header = f"{'Metric':<12}" + "".join(f"{k:>14}" for k in results)
    print(header)
    print("-" * 52)
    for metric in ("Recall@5", "Recall@10", "MRR"):
        row = f"{metric:<12}"
        vals = [results[k][metric] for k in results]
        winner_idx = int(np.argmax(vals))
        for i, (k, v) in enumerate(zip(results, vals)):
            mark = " ✅" if i == winner_idx else "   "
            row += f"{v:>12.4f}{mark}"
        print(row)
    print("=" * 52)

    # Save results
    out = Path("results/ab_embeddings.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("\n💾 Results saved to %s", out)


if __name__ == "__main__":
    main()
