"""
Generate evaluation charts for the final report.

Usage:
    python -m eval.plot_results

Outputs (saved to results/figures/):
    - recall_by_category.png
    - topk_vs_mmr.png
    - recall_curve.png
    - ab_model_comparison.png
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sentence_transformers import SentenceTransformer

import faiss
from pipeline.config import (
    BOOKCARDS_PATH, INDEX_DIR, EMBEDDING_MODEL_NAME,
    E5_QUERY_PREFIX
)

OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUERIES_PATH = Path("eval/queries.csv")

# ── Colors ────────────────────────────────────────────────────────────
C_BLUE   = "#4C72B0"
C_ORANGE = "#DD8452"
C_GREEN  = "#55A868"
C_RED    = "#C44E52"
C_GRAY   = "#8C8C8C"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})


# ── Load index ────────────────────────────────────────────────────────
def load():
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "id_mapping.pkl", "rb") as f:
        book_ids = pickle.load(f)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    queries_df = pd.read_csv(QUERIES_PATH)
    return index, book_ids, model, queries_df


def retrieve(query, index, book_ids, model, k=10):
    q_emb = model.encode(
        [E5_QUERY_PREFIX + query], normalize_embeddings=True
    ).astype("float32")
    _, indices = index.search(q_emb, min(k, index.ntotal))
    return [book_ids[i] for i in indices[0] if i >= 0]


def recall_at_k(retrieved, gold, k):
    return len(set(retrieved[:k]) & set(gold)) / len(gold) if gold else 0.0


def mrr_score(retrieved, gold):
    gold_set = set(gold)
    for rank, bid in enumerate(retrieved, 1):
        if bid in gold_set:
            return 1.0 / rank
    return 0.0


# ── Compute per-query metrics ─────────────────────────────────────────
def compute_metrics(queries_df, index, book_ids, model):
    rows = []
    for _, row in queries_df.iterrows():
        gold = [g.strip() for g in str(row["relevant_book_ids"]).split(",")]
        retrieved = retrieve(row["query"], index, book_ids, model, k=10)
        rows.append({
            "query_id":   row["query_id"],
            "category":   row["category"],
            "difficulty": row["difficulty"],
            "recall1":    recall_at_k(retrieved, gold, 1),
            "recall3":    recall_at_k(retrieved, gold, 3),
            "recall5":    recall_at_k(retrieved, gold, 5),
            "recall10":   recall_at_k(retrieved, gold, 10),
            "mrr":        mrr_score(retrieved, gold),
        })
    return pd.DataFrame(rows)


# ── Plot 1: Recall@5 by Category ─────────────────────────────────────
def plot_recall_by_category(df):
    cat = (
        df.groupby("category")[["recall5", "mrr"]]
        .mean()
        .sort_values("recall5", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(cat))
    ax.barh(y - 0.2, cat["recall5"], height=0.35, color=C_BLUE,   label="Recall@5")
    ax.barh(y + 0.2, cat["mrr"],     height=0.35, color=C_ORANGE, label="MRR")
    ax.set_yticks(y)
    ax.set_yticklabels(cat.index, fontsize=10)
    ax.set_xlabel("Score", fontsize=11)
    ax.set_title("Retrieval Quality by Category (E5-large, Top-K)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1.05)
    for i, (r5, mr) in enumerate(zip(cat["recall5"], cat["mrr"])):
        ax.text(r5 + 0.01, i - 0.2, f"{r5:.2f}", va="center", fontsize=8)
        ax.text(mr + 0.01, i + 0.2, f"{mr:.2f}", va="center", fontsize=8)

    plt.tight_layout()
    path = OUT_DIR / "recall_by_category.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✅ {path}")


# ── Plot 2: Top-K vs MMR (grouped bar) ───────────────────────────────
def plot_topk_vs_mmr():
    # Load current eval results dynamically
    eval_data = json.loads(Path("results/retrieval_evaluation.json").read_text())
    tk = eval_data["top_k"]["summary"]
    mm = eval_data["mmr"]["summary"]
    n_queries = int(tk["num_queries"])

    metrics = ["Recall@5", "Recall@10", "MRR"]
    topk = [tk["Recall@5"], tk["Recall@10"], tk["MRR"]]
    mmr  = [mm["Recall@5"], mm["Recall@10"], mm["MRR"]]

    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, topk, width=0.35, color=C_BLUE,   label="Top-K")
    ax.bar(x + 0.2, mmr,  width=0.35, color=C_GREEN,  label="MMR")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Top-K vs MMR Retrieval (E5-large, {n_queries} queries)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0.5, 1.05)
    for i, (t, m) in enumerate(zip(topk, mmr)):
        ax.text(i - 0.2, t + 0.005, f"{t:.3f}", ha="center", fontsize=9)
        ax.text(i + 0.2, m + 0.005, f"{m:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    path = OUT_DIR / "topk_vs_mmr.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✅ {path}")


# ── Plot 3: Recall@K curve ────────────────────────────────────────────
def plot_recall_curve(df):
    ks = [1, 3, 5, 10]
    cols = ["recall1", "recall3", "recall5", "recall10"]
    means = [df[c].mean() for c in cols]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, means, marker="o", color=C_BLUE, linewidth=2, markersize=8)
    for k, v in zip(ks, means):
        ax.annotate(f"{v:.3f}", (k, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=10)
    ax.set_xticks(ks)
    ax.set_xlabel("K", fontsize=11)
    ax.set_ylabel("Recall@K", fontsize=11)
    ax.set_title(f"Recall@K Curve (E5-large, Top-K, {len(df)} queries)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = OUT_DIR / "recall_curve.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✅ {path}")


# ── Plot 4: A/B Model Comparison ─────────────────────────────────────
def plot_ab_comparison():
    ab = json.loads(Path("results/ab_embeddings.json").read_text())
    metrics = ["Recall@5", "Recall@10", "MRR"]
    minilm = [ab["MiniLM"][m] for m in metrics]
    e5     = [ab["E5-large"][m] for m in metrics]

    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars1 = ax.bar(x - 0.2, minilm, width=0.35, color=C_GRAY,  label="MiniLM (baseline)")
    bars2 = ax.bar(x + 0.2, e5,     width=0.35, color=C_BLUE,  label="E5-large (новый)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    n = ab.get("n_queries", ab.get("MiniLM", {}).get("n_queries", "?"))
    ax.set_title(f"A/B: MiniLM vs multilingual-E5-large ({n} queries)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0.5, 1.05)

    for i, (m, e) in enumerate(zip(minilm, e5)):
        ax.text(i - 0.2, m + 0.005, f"{m:.3f}", ha="center", fontsize=9)
        ax.text(i + 0.2, e + 0.005, f"{e:.3f}", ha="center", fontsize=9, color=C_BLUE, fontweight="bold")
        delta = e - m
        ax.text(i + 0.2, e + 0.025, f"+{delta:.3f}", ha="center", fontsize=8, color=C_GREEN)

    plt.tight_layout()
    path = OUT_DIR / "ab_model_comparison.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✅ {path}")


# ── Plot 5: Recall@5 by Difficulty ───────────────────────────────────
def plot_by_difficulty(df):
    diff = (
        df.groupby("difficulty")[["recall5", "recall10", "mrr"]]
        .mean()
        .reindex(["easy", "medium", "hard"])
    )

    x = np.arange(len(diff))
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.25
    ax.bar(x - w,   diff["recall5"],  width=w, color=C_BLUE,   label="Recall@5")
    ax.bar(x,       diff["recall10"], width=w, color=C_GREEN,  label="Recall@10")
    ax.bar(x + w,   diff["mrr"],      width=w, color=C_ORANGE, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy", "Medium", "Hard"], fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Retrieval by Difficulty (E5-large, Top-K)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = OUT_DIR / "recall_by_difficulty.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✅ {path}")


# ── Main ──────────────────────────────────────────────────────────────
def main():
    print("Loading index and model...")
    index, book_ids, model, queries_df = load()

    print("Computing per-query metrics...")
    df = compute_metrics(queries_df, index, book_ids, model)
    df.to_csv("results/metrics_per_query.csv", index=False)
    print(f"  ✅ results/metrics_per_query.csv")

    print("\nGenerating charts...")
    plot_recall_by_category(df)
    plot_topk_vs_mmr()
    plot_recall_curve(df)
    plot_ab_comparison()
    plot_by_difficulty(df)

    print(f"\n🎉 All charts saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
