"""
Paired bootstrap significance test: MiniLM vs E5-large.

Compares Recall@5, Recall@10, MRR per-query and reports:
- Mean ± 95% CI for each model
- Δ with 95% CI
- p-value (proportion of bootstrap samples where Δ ≤ 0)

Usage:
    python -m eval.bootstrap_test

Reference:
    Efron & Tibshirani (1994), "An Introduction to the Bootstrap"
    Berg-Kirkpatrick et al. (2012), "An Empirical Investigation of Statistical
    Significance in NLP"
"""

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

QUERIES_PATH = Path("eval/queries.csv")
INDEX_DIR    = Path("artifacts/index")
N_BOOTSTRAP  = 10_000
SEED         = 42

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


# ── Metric helpers ────────────────────────────────────────────────────
def recall_at_k(retrieved, gold, k):
    return len(set(retrieved[:k]) & set(gold)) / len(gold) if gold else 0.0


def mrr_score(retrieved, gold):
    gs = set(gold)
    for rank, b in enumerate(retrieved, 1):
        if b in gs:
            return 1.0 / rank
    return 0.0


# ── Load bookcards and build in-memory index ──────────────────────────
def build_inmem_index(bookcards, model, passage_prefix):
    from pipeline.index import build_embedding_text
    texts    = [passage_prefix + build_embedding_text(c) for c in bookcards]
    book_ids = [c["book_id"] for c in bookcards]
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embs = np.array(embs, dtype="float32")
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    return idx, book_ids


def get_per_query_scores(queries_df, model, passage_prefix, query_prefix, bookcards):
    idx, book_ids = build_inmem_index(bookcards, model, passage_prefix)
    rows = []
    for _, row in queries_df.iterrows():
        gold = [g.strip() for g in str(row["relevant_book_ids"]).split(",")]
        q_emb = model.encode(
            [query_prefix + row["query"]], normalize_embeddings=True
        ).astype("float32")
        _, indices = idx.search(q_emb, 10)
        retrieved = [book_ids[i] for i in indices[0] if i >= 0]
        rows.append({
            "r5":  recall_at_k(retrieved, gold, 5),
            "r10": recall_at_k(retrieved, gold, 10),
            "mrr": mrr_score(retrieved, gold),
        })
    return pd.DataFrame(rows)


# ── Paired bootstrap ──────────────────────────────────────────────────
def paired_bootstrap(scores_a: np.ndarray, scores_b: np.ndarray, n: int = N_BOOTSTRAP, seed: int = SEED):
    """
    Returns (mean_a, mean_b, delta, ci_low, ci_high, p_value).
    p_value = fraction of bootstrap samples where delta_b - delta_a <= 0.
    """
    rng = np.random.default_rng(seed)
    n_q = len(scores_a)
    delta_obs = scores_b.mean() - scores_a.mean()
    boot_deltas = []
    for _ in range(n):
        idx = rng.integers(0, n_q, size=n_q)
        boot_deltas.append(scores_b[idx].mean() - scores_a[idx].mean())
    boot_deltas = np.array(boot_deltas)
    ci_low  = np.percentile(boot_deltas, 2.5)
    ci_high = np.percentile(boot_deltas, 97.5)
    p_value = float(np.mean(boot_deltas <= 0))
    return {
        "mean_a":    float(scores_a.mean()),
        "mean_b":    float(scores_b.mean()),
        "delta_obs": float(delta_obs),
        "ci_95_low": float(ci_low),
        "ci_95_high":float(ci_high),
        "p_value":   p_value,
        "significant": p_value < 0.05,
    }


def main():
    import json as json_mod
    queries_df = pd.read_csv(QUERIES_PATH)
    bookcards  = json_mod.loads(Path("artifacts/bookcards.json").read_text(encoding="utf-8"))

    per_query = {}
    for label, cfg in MODELS.items():
        print(f"\nLoading {label} ({cfg['name']})...")
        model = SentenceTransformer(cfg["name"])
        df = get_per_query_scores(
            queries_df, model,
            cfg["passage_prefix"], cfg["query_prefix"],
            bookcards,
        )
        per_query[label] = df
        print(f"  Mean Recall@5={df['r5'].mean():.4f}  Recall@10={df['r10'].mean():.4f}  MRR={df['mrr'].mean():.4f}")

    # Bootstrap
    print(f"\n\nRunning paired bootstrap (n={N_BOOTSTRAP:,})...")
    results = {}
    for metric, col in [("Recall@5", "r5"), ("Recall@10", "r10"), ("MRR", "mrr")]:
        a = per_query["MiniLM"][col].values
        b = per_query["E5-large"][col].values
        res = paired_bootstrap(a, b)
        results[metric] = res

    # Print table
    print("\n" + "="*72)
    print("  PAIRED BOOTSTRAP CI — MiniLM (A) vs E5-large (B)")
    print(f"  N queries={len(queries_df)}, Bootstrap iterations={N_BOOTSTRAP:,}, Seed={SEED}")
    print("="*72)
    hdr = f"{'Metric':<12} {'Mean A':>8} {'Mean B':>8} {'Δ':>8} {'95% CI Δ':>20} {'p-value':>10} {'Sig?':>6}"
    print(hdr)
    print("-"*72)
    for metric, res in results.items():
        ci = f"[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}]"
        sig = "✅ YES" if res["significant"] else "❌ NO"
        print(f"{metric:<12} {res['mean_a']:>8.4f} {res['mean_b']:>8.4f} {res['delta_obs']:>+8.4f} {ci:>20} {res['p_value']:>10.4f} {sig:>6}")
    print("="*72)
    print("p-value = P(Δ_bootstrap ≤ 0) under null hypothesis (A ≥ B)")
    print("Significant if p < 0.05")

    # Save
    out = Path("results/bootstrap_ci.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json_mod.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n💾 Saved to {out}")


if __name__ == "__main__":
    main()
