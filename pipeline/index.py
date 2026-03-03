"""
Step 6 — Build embeddings and FAISS vector index from BookCards.

Embeds concatenated BookCard fields and saves a FAISS index + ID mapping.

Usage:
    python -m pipeline.index          # build/rebuild index
    python -m pipeline.index --test   # build + test retrieval with a sample query
"""

import argparse
import json
import logging
import pickle
import sys

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.config import (
    BOOKCARDS_PATH,
    INDEX_DIR,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    E5_QUERY_PREFIX,
    E5_PASSAGE_PREFIX,
    DEFAULT_TOP_K,
    MMR_LAMBDA,
    ensure_dirs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def build_embedding_text(card: dict) -> str:
    """
    Concatenate BookCard fields for embedding.
    Concise but distinctive: title/author anchor + summary_short + tags + takeaways.
    Avoids long-form text that dilutes the semantic signal.
    """
    parts = []

    # Identity anchors — critical for disambiguation between similar books
    title = card.get("title", "")
    author = card.get("author", "")
    genre = card.get("genre", "")
    if title or author:
        parts.append(f"Книга: {title}. Автор: {author}. Жанр: {genre}.")

    summary_short = card.get("summary_short", "")
    if summary_short:
        parts.append(summary_short)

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

    return "\n".join(parts)


def build_index():
    """
    Build FAISS index from bookcards.json.

    Saves:
        - artifacts/index/faiss.index — the FAISS index
        - artifacts/index/id_mapping.pkl — list of book_ids in index order
        - artifacts/index/metadata.json — embedding model info
    """
    ensure_dirs()

    if not BOOKCARDS_PATH.exists():
        logger.error("bookcards.json not found at %s", BOOKCARDS_PATH)
        sys.exit(1)

    bookcards = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))
    if not bookcards:
        logger.error("bookcards.json is empty.")
        sys.exit(1)

    logger.info("Loading embedding model: %s ...", EMBEDDING_MODEL_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Build texts and IDs
    texts = []
    book_ids = []
    for card in bookcards:
        emb_text = E5_PASSAGE_PREFIX + build_embedding_text(card)
        texts.append(emb_text)
        book_ids.append(card["book_id"])
        logger.info("  [%s] %s — %d chars", card["book_id"], card["title"], len(emb_text))

    # Encode
    logger.info("Encoding %d BookCard texts...", len(texts))
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Build FAISS index (Inner Product for normalized vectors = cosine similarity)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    logger.info("FAISS index built: %d vectors, dim=%d", index.ntotal, dim)

    # Save
    faiss_path = INDEX_DIR / "faiss.index"
    faiss.write_index(index, str(faiss_path))

    mapping_path = INDEX_DIR / "id_mapping.pkl"
    with open(mapping_path, "wb") as f:
        pickle.dump(book_ids, f)

    meta = {
        "model_name": EMBEDDING_MODEL_NAME,
        "dimension": dim,
        "num_vectors": index.ntotal,
        "book_ids": book_ids,
    }
    meta_path = INDEX_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("✅ Index saved to %s/", INDEX_DIR)
    return index, book_ids, model


def load_index():
    """Load the FAISS index, ID mapping, and embedding model."""
    faiss_path = INDEX_DIR / "faiss.index"
    mapping_path = INDEX_DIR / "id_mapping.pkl"

    if not faiss_path.exists() or not mapping_path.exists():
        raise FileNotFoundError(
            f"Index files not found in {INDEX_DIR}. Run `python -m pipeline.index` first."
        )

    index = faiss.read_index(str(faiss_path))
    with open(mapping_path, "rb") as f:
        book_ids = pickle.load(f)

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return index, book_ids, model


def retrieve_top_k(
    query: str,
    index: faiss.Index,
    book_ids: list[str],
    model: SentenceTransformer,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Retrieve top-k most similar book IDs for a query.
    Returns list of {"book_id": ..., "score": ...}.
    """
    query_emb = model.encode([E5_QUERY_PREFIX + query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_emb, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append({
            "book_id": book_ids[idx],
            "score": float(score),
        })
    return results


def retrieve_mmr(
    query: str,
    index: faiss.Index,
    book_ids: list[str],
    model: SentenceTransformer,
    top_k: int = DEFAULT_TOP_K,
    candidates_k: int = 30,
    lambda_param: float = MMR_LAMBDA,
) -> list[dict]:
    """
    Maximal Marginal Relevance retrieval for diversity.
    """
    query_emb = model.encode([E5_QUERY_PREFIX + query], normalize_embeddings=True).astype("float32")

    # Get more candidates than needed
    fetch_k = min(candidates_k, index.ntotal)
    scores, indices = index.search(query_emb, fetch_k)

    # Reconstruct candidate embeddings
    candidate_embs = []
    valid_candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        emb = index.reconstruct(int(idx))
        candidate_embs.append(emb)
        valid_candidates.append({"book_id": book_ids[idx], "score": float(score), "idx": int(idx)})

    if not valid_candidates:
        return []

    candidate_embs = np.array(candidate_embs)

    # MMR selection
    selected = []
    remaining = list(range(len(valid_candidates)))

    while len(selected) < top_k and remaining:
        best_idx = -1
        best_score = -float("inf")

        for i in remaining:
            # Relevance to query
            relevance = valid_candidates[i]["score"]

            # Max similarity to already selected
            if selected:
                selected_embs = candidate_embs[selected]
                sim_to_selected = np.dot(selected_embs, candidate_embs[i])
                max_sim = float(np.max(sim_to_selected))
            else:
                max_sim = 0.0

            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        selected.append(best_idx)
        remaining.remove(best_idx)

    results = []
    for idx in selected:
        cand = valid_candidates[idx]
        results.append({"book_id": cand["book_id"], "score": cand["score"]})

    return results


# ── CLI ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS vector index")
    parser.add_argument("--test", action="store_true", help="Test retrieval after building")
    args = parser.parse_args()

    index, book_ids, model = build_index()

    if args.test:
        test_query = "Хочу книгу про продуктивность и управление временем"
        logger.info("\n🔍 Test query: %s", test_query)

        results = retrieve_top_k(test_query, index, book_ids, model, top_k=5)
        logger.info("Top-K results:")
        for r in results:
            logger.info("  %s (score: %.4f)", r["book_id"], r["score"])

        results_mmr = retrieve_mmr(test_query, index, book_ids, model, top_k=5)
        logger.info("MMR results:")
        for r in results_mmr:
            logger.info("  %s (score: %.4f)", r["book_id"], r["score"])
