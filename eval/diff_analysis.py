"""
Diff analysis: MiniLM vs E5-large per query + enrichment anomaly investigation.

Usage:
    python -m eval.diff_analysis
"""

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

QUERIES_PATH = Path("eval/queries.csv")
BOOKCARDS_PATH = Path("artifacts/bookcards.json")

# ── Embedding text variants ───────────────────────────────────────────
def build_text_original(card: dict) -> str:
    """Original: only summary_long + tags + takeaways + audience (no title/author)."""
    parts = []
    for f in ["summary_long"]:
        v = card.get(f, "")
        if v:
            parts.append(v)
    tags = card.get("tags", [])
    if tags:
        parts.append("Теги: " + ", ".join(tags))
    ta = card.get("key_takeaways", [])
    if ta:
        parts.append("Ключевые идеи: " + "; ".join(ta))
    aud = card.get("audience", "")
    if aud:
        parts.append("Для кого: " + aud)
    return "\n".join(parts)


def build_text_enriched(card: dict) -> str:
    """Enriched: + title/author/genre/summary_short/when_not_recommended."""
    parts = []
    t, a, g = card.get("title",""), card.get("author",""), card.get("genre","")
    if t or a:
        parts.append(f"Книга: {t}. Автор: {a}. Жанр: {g}.")
    for f in ["summary_short"]:
        v = card.get(f, "")
        if v:
            parts.append(v)
    tags = card.get("tags", [])
    if tags:
        parts.append("Теги: " + ", ".join(tags))
    ta = card.get("key_takeaways", [])
    if ta:
        parts.append("Ключевые идеи: " + "; ".join(ta))
    aud = card.get("audience", "")
    if aud:
        parts.append("Для кого: " + aud)
    when = card.get("when_not_recommended", "")
    if when:
        if isinstance(when, list):
            when = "; ".join(when)
        parts.append("Не подойдёт если: " + when)
    return "\n".join(parts)


# ── Build index ───────────────────────────────────────────────────────
def build_index(bookcards, model, text_fn, prefix=""):
    texts = [prefix + text_fn(c) for c in bookcards]
    book_ids = [c["book_id"] for c in bookcards]
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embs = np.array(embs, dtype="float32")
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    return idx, book_ids


def get_hits(queries_df, model, idx, book_ids, query_prefix="", k=10):
    """Returns list of (hit_position or None, retrieved_list) per query."""
    results = []
    for _, row in queries_df.iterrows():
        gold = set(g.strip() for g in str(row["relevant_book_ids"]).split(","))
        q_emb = model.encode(
            [query_prefix + row["query"]], normalize_embeddings=True
        ).astype("float32")
        _, indices = idx.search(q_emb, k)
        retrieved = [book_ids[i] for i in indices[0] if i >= 0]
        hit_pos = None
        for rank, bid in enumerate(retrieved, 1):
            if bid in gold:
                hit_pos = rank
                break
        results.append({"hit_pos": hit_pos, "retrieved": retrieved})
    return results


# ── Main ──────────────────────────────────────────────────────────────
def main():
    bookcards  = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))
    queries_df = pd.read_csv(QUERIES_PATH)
    id_to_title = {c["book_id"]: c["title"] for c in bookcards}

    # ── Load models ──────────────────────────────────────────────────
    print("Loading MiniLM...")
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    print("Loading E5-large...")
    e5 = SentenceTransformer("intfloat/multilingual-e5-large")

    # ── Build indices ────────────────────────────────────────────────
    print("\nBuilding indices...")
    idx_mini_orig, bids = build_index(bookcards, minilm, build_text_original, prefix="")
    idx_mini_enr,  _    = build_index(bookcards, minilm, build_text_enriched, prefix="")
    idx_e5,        _    = build_index(bookcards, e5, build_text_enriched, prefix="passage: ")

    # ── Get hit positions ────────────────────────────────────────────
    hits_mini_orig = get_hits(queries_df, minilm, idx_mini_orig, bids, query_prefix="")
    hits_mini_enr  = get_hits(queries_df, minilm, idx_mini_enr, bids, query_prefix="")
    hits_e5        = get_hits(queries_df, e5, idx_e5, bids, query_prefix="query: ")

    # ════════════════════════════════════════════════════════════════
    # SECTION 1: MiniLM (enriched) vs E5-large Wins/Losses
    # ════════════════════════════════════════════════════════════════
    print("\n\n" + "="*90)
    print("  SECTION 1: MiniLM-enriched vs E5-large | Per-Query Diff")
    print("="*90)
    print(f"{'#':<4} {'Query (60ch)':<62} {'MiniLM':>8} {'E5':>8} {'Result':>10}")
    print("-"*90)

    wins_e5 = losses_e5 = ties = 0
    diff_rows = []

    for i, (_, row) in enumerate(queries_df.iterrows()):
        q_short = row["query"][:60]
        gold = set(g.strip() for g in str(row["relevant_book_ids"]).split(","))
        mp = hits_mini_enr[i]["hit_pos"]
        ep = hits_e5[i]["hit_pos"]

        # Result classification
        if mp is None and ep is None:
            result = "BOTH MISS"
            wins_e5 += 0
        elif mp is None:
            result = "E5 WIN 🟢"
            wins_e5 += 1
        elif ep is None:
            result = "E5 LOSS 🔴"
            losses_e5 += 1
        elif ep < mp:
            result = f"E5 WIN 🟢 +{mp-ep}"
            wins_e5 += 1
        elif ep > mp:
            result = f"E5 LOSS 🔴 -{ep-mp}"
            losses_e5 += 1
        else:
            result = "TIE ➡️"
            ties += 1

        mp_str = str(mp) if mp else "MISS"
        ep_str = str(ep) if ep else "MISS"
        print(f"{i+1:<4} {q_short:<62} {mp_str:>8} {ep_str:>8} {result:>10}")

        diff_rows.append({
            "query_id":   row["query_id"],
            "query":      row["query"],
            "category":   row["category"],
            "difficulty": row["difficulty"],
            "gold_ids":   str(row["relevant_book_ids"]),
            "mini_enr_pos": mp,
            "e5_pos":       ep,
            "result":       result,
        })

    print("-"*90)
    print(f"  E5 Wins: {wins_e5}  |  Losses: {losses_e5}  |  Ties: {ties}")
    print(f"  E5 win rate: {wins_e5/(wins_e5+losses_e5+ties):.1%}")

    # ════════════════════════════════════════════════════════════════
    # SECTION 2: Enrichment anomaly — MiniLM orig vs MiniLM enriched
    # ════════════════════════════════════════════════════════════════
    print("\n\n" + "="*90)
    print("  SECTION 2: Enrichment Anomaly | MiniLM-original vs MiniLM-enriched")
    print("  Recall@5: 0.800 → 0.758 (-0.042)  |  MRR: 0.707 → 0.726 (+0.019)")
    print("="*90)

    regressions = []
    improvements = []

    for i, (_, row) in enumerate(queries_df.iterrows()):
        gold = set(g.strip() for g in str(row["relevant_book_ids"]).split(","))
        op = hits_mini_orig[i]["hit_pos"]
        ep = hits_mini_enr[i]["hit_pos"]

        orig_in5 = op is not None and op <= 5
        enr_in5  = ep is not None and ep <= 5

        if orig_in5 and not enr_in5:
            regressions.append((i, row, op, ep))
        elif not orig_in5 and enr_in5:
            improvements.append((i, row, op, ep))

    print(f"\n  Queries where enrichment HURT Recall@5 ({len(regressions)}):")
    print(f"  {'Query':<60} {'Orig pos':>10} {'Enr pos':>10}")
    print("  " + "-"*82)
    for i, row, op, ep in regressions:
        ep_str = str(ep) if ep else "MISS"
        print(f"  {row['query'][:60]:<60} {op:>10} {ep_str:>10}")
        # Show what may have pulled embedding away
        gold_ids = [g.strip() for g in str(row["relevant_book_ids"]).split(",")]
        retrieved_orig = hits_mini_orig[i]["retrieved"][:5]
        retrieved_enr  = hits_mini_enr[i]["retrieved"][:5]
        # Book that displaced the correct one
        wrong_top = [b for b in retrieved_enr[:3] if b not in gold_ids]
        if wrong_top:
            wrong_book = id_to_title.get(wrong_top[0], wrong_top[0])
            print(f"  {'':>4}→ Wrong #1: [{wrong_top[0]}] {wrong_book[:55]}")
        # What's in the enriched text of the wrong book that could pull it up
        for c in bookcards:
            if c["book_id"] == wrong_top[0] if wrong_top else "":
                wn = c.get("when_not_recommended", "")
                if isinstance(wn, list): wn = "; ".join(wn[:1])
                print(f"  {'':>4}   tags: {c.get('tags',[][:3])}")
                break
        print()

    print(f"\n  Queries where enrichment HELPED Recall@5 ({len(improvements)}):")
    print(f"  {'Query':<60} {'Orig pos':>10} {'Enr pos':>10}")
    print("  " + "-"*82)
    for i, row, op, ep in improvements:
        op_str = str(op) if op else "MISS"
        print(f"  {row['query'][:60]:<60} {op_str:>10} {ep:>10}")

    # ── Hypothesis ──────────────────────────────────────────────────
    print("\n\n" + "="*90)
    print("  SECTION 3: Hypothesis — why enrichment hurts MiniLM top-5 but helps MRR")
    print("="*90)
    print("""
  MiniLM (384-dim, symmetric similarity) обучен на sentence pairs.
  При добавлении longer context (title + summary_short + when_not):

  1. DILUTION эффект: 384-dim вектор пытается закодировать больше информации —
     специфические детали (теги, аудитория, ограничения) "размывают" главный сигнал.

  2. FALSE NEIGHBORS: поля вроде "Не подойдёт если: вы уже знакомы с психологией"
     содержат слова из других книг → небольшой косинусный сдвиг у конкурентов.

  3. Но MRR всё равно растёт: добавление title/author "якорит" книгу уникально,
     что помогает точным запросам по автору/названию попасть выше.

  4. E5-large (1024-dim, asymmetric retrieval) не страдает от этого:
     модель обучена именно на passage retrieval — длинный passage текст = norm.
  
  ВЫВОД: Enriched text нужен именно с E5-large. Для MiniLM оптимально было бы
  оставить только summary_short + tags (без when_not_recommended).
""")

    # Save diff table
    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv("results/diff_analysis.csv", index=False, encoding="utf-8")
    print("💾 Saved to results/diff_analysis.csv")


if __name__ == "__main__":
    main()
