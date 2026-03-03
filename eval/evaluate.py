"""
Evaluation harness — compute retrieval and generation quality metrics.

Metrics:
    - Recall@5, Recall@10
    - MRR (Mean Reciprocal Rank)
    - Generation quality (manual rubric)

Usage:
    python -m eval.evaluate                      # run all evaluations
    python -m eval.evaluate --retrieval-only      # retrieval metrics only
    python -m eval.evaluate --compare-prompts     # compare baseline vs improved
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.config import BOOKCARDS_PATH, INDEX_DIR, PROJECT_ROOT
from pipeline.index import load_index, retrieve_top_k, retrieve_mmr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_eval_queries() -> pd.DataFrame:
    """Load evaluation queries with gold labels."""
    queries_path = EVAL_DIR / "queries.csv"
    df = pd.read_csv(queries_path)

    # Parse relevant_book_ids into lists of zero-padded strings
    df["gold_ids"] = df["relevant_book_ids"].apply(
        lambda x: [bid.strip() for bid in str(x).split(",")]
    )
    return df


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Compute Recall@K: fraction of gold IDs found in top-K retrieved."""
    top_k = set(retrieved_ids[:k])
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return len(top_k & gold) / len(gold)


def reciprocal_rank(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """Compute Reciprocal Rank: 1/rank of first relevant result."""
    gold = set(gold_ids)
    for i, rid in enumerate(retrieved_ids):
        if rid in gold:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_retrieval(use_mmr: bool = False) -> pd.DataFrame:
    """
    Evaluate retrieval quality across all queries.

    Returns DataFrame with per-query metrics.
    """
    df = load_eval_queries()
    index, book_ids, model = load_index()

    results = []
    for _, row in df.iterrows():
        query = row["query"]
        gold = row["gold_ids"]

        # Retrieve
        if use_mmr:
            retrieved = retrieve_mmr(query, index, book_ids, model, top_k=10)
        else:
            retrieved = retrieve_top_k(query, index, book_ids, model, top_k=10)

        retrieved_ids = [r["book_id"] for r in retrieved]

        r5 = recall_at_k(retrieved_ids, gold, 5)
        r10 = recall_at_k(retrieved_ids, gold, 10)
        rr = reciprocal_rank(retrieved_ids, gold)

        results.append({
            "query_id": row["query_id"],
            "query": query,
            "gold_ids": gold,
            "retrieved_ids": retrieved_ids[:10],
            "recall@5": r5,
            "recall@10": r10,
            "reciprocal_rank": rr,
            "category": row.get("category", ""),
            "difficulty": row.get("difficulty", ""),
        })

    return pd.DataFrame(results)


def compute_summary_metrics(results_df: pd.DataFrame) -> dict:
    """Compute aggregate metrics from per-query results."""
    return {
        "Recall@5": float(results_df["recall@5"].mean()),
        "Recall@10": float(results_df["recall@10"].mean()),
        "MRR": float(results_df["reciprocal_rank"].mean()),
        "num_queries": len(results_df),
    }


def evaluate_by_category(results_df: pd.DataFrame) -> pd.DataFrame:
    """Break down metrics by query category."""
    return results_df.groupby("category").agg(
        num_queries=("query_id", "count"),
        avg_recall5=("recall@5", "mean"),
        avg_recall10=("recall@10", "mean"),
        avg_mrr=("reciprocal_rank", "mean"),
    ).round(4).reset_index()


def evaluate_by_difficulty(results_df: pd.DataFrame) -> pd.DataFrame:
    """Break down metrics by difficulty level."""
    return results_df.groupby("difficulty").agg(
        num_queries=("query_id", "count"),
        avg_recall5=("recall@5", "mean"),
        avg_recall10=("recall@10", "mean"),
        avg_mrr=("reciprocal_rank", "mean"),
    ).round(4).reset_index()


def compare_retrieval_methods() -> dict:
    """Compare Top-K vs MMR retrieval."""
    logger.info("Evaluating Top-K retrieval...")
    topk_results = evaluate_retrieval(use_mmr=False)
    topk_metrics = compute_summary_metrics(topk_results)

    logger.info("Evaluating MMR retrieval...")
    mmr_results = evaluate_retrieval(use_mmr=True)
    mmr_metrics = compute_summary_metrics(mmr_results)

    return {
        "top_k": topk_metrics,
        "mmr": mmr_metrics,
    }


def save_results(results: dict, filename: str):
    """Save results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("📊 Results saved to %s", path)


def run_full_evaluation():
    """Run complete evaluation pipeline."""
    logger.info("═══ Running full evaluation ═══")

    # 1. Retrieval evaluation (Top-K)
    logger.info("\n📊 Top-K Retrieval Metrics:")
    topk_results = evaluate_retrieval(use_mmr=False)
    topk_metrics = compute_summary_metrics(topk_results)
    for k, v in topk_metrics.items():
        logger.info("  %s: %.4f", k, v if isinstance(v, float) else v)

    # 2. Retrieval evaluation (MMR)
    logger.info("\n📊 MMR Retrieval Metrics:")
    mmr_results = evaluate_retrieval(use_mmr=True)
    mmr_metrics = compute_summary_metrics(mmr_results)
    for k, v in mmr_metrics.items():
        logger.info("  %s: %.4f", k, v if isinstance(v, float) else v)

    # 3. By category
    logger.info("\n📊 By Category (Top-K):")
    cat_df = evaluate_by_category(topk_results)
    logger.info("\n%s", cat_df.to_string(index=False))

    # 4. By difficulty
    logger.info("\n📊 By Difficulty (Top-K):")
    diff_df = evaluate_by_difficulty(topk_results)
    logger.info("\n%s", diff_df.to_string(index=False))

    # 5. Save all results
    all_results = {
        "top_k": {
            "summary": topk_metrics,
            "per_query": topk_results.to_dict("records"),
        },
        "mmr": {
            "summary": mmr_metrics,
            "per_query": mmr_results.to_dict("records"),
        },
        "by_category": cat_df.to_dict("records"),
        "by_difficulty": diff_df.to_dict("records"),
    }
    save_results(all_results, "retrieval_evaluation.json")

    # 6. Comparison table
    logger.info("\n══════════════════════════════════════════")
    logger.info("  COMPARISON: Top-K vs MMR")
    logger.info("══════════════════════════════════════════")
    logger.info("  %-12s  %-8s  %-8s", "Metric", "Top-K", "MMR")
    logger.info("  %-12s  %-8.4f  %-8.4f", "Recall@5", topk_metrics["Recall@5"], mmr_metrics["Recall@5"])
    logger.info("  %-12s  %-8.4f  %-8.4f", "Recall@10", topk_metrics["Recall@10"], mmr_metrics["Recall@10"])
    logger.info("  %-12s  %-8.4f  %-8.4f", "MRR", topk_metrics["MRR"], mmr_metrics["MRR"])
    logger.info("══════════════════════════════════════════")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG system")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--compare-prompts", action="store_true")
    args = parser.parse_args()

    run_full_evaluation()
