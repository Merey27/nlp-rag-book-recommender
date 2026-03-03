"""
Aggregate manually-filled generation evaluation rubric.

Usage (after filling results/generation_eval_rubric.csv):
    python -m eval.aggregate_gen_eval
"""

import pandas as pd
from pathlib import Path

RUBRIC_PATH = Path("results/generation_eval_rubric.csv")
OUT_PATH    = Path("results/generation_eval_summary.md")


def main():
    # Skip comment lines (starting with #)
    lines = [l for l in RUBRIC_PATH.read_text(encoding="utf-8").splitlines()
             if not l.startswith("#") and l.strip()]
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines)))

    # Drop rows where scores not filled yet
    score_cols = ["relevance_1_5", "grounded_0_1", "citation_ok_0_1", "hallucination_0_1"]
    df_filled = df.dropna(subset=score_cols)
    n = len(df_filled)

    if n == 0:
        print("⚠️  No filled rows found. Fill the rubric CSV first.")
        return

    print(f"Evaluating {n} filled responses...\n")

    # Aggregates
    avg_rel   = df_filled["relevance_1_5"].mean()
    pct_grnd  = df_filled["grounded_0_1"].mean() * 100
    pct_cite  = df_filled["citation_ok_0_1"].mean() * 100
    pct_no_hal= df_filled["hallucination_0_1"].mean() * 100  # 1 = no hallucination

    print("=" * 55)
    print("  Generation Evaluation Summary")
    print("=" * 55)
    print(f"  Queries evaluated  : {n}")
    print(f"  Avg Relevance (1-5): {avg_rel:.2f}")
    print(f"  Grounded (%)       : {pct_grnd:.0f}%")
    print(f"  Citation OK (%)    : {pct_cite:.0f}%")
    print(f"  No Hallucination(%): {pct_no_hal:.0f}%")
    print("=" * 55)

    # By difficulty
    print("\nBy difficulty:")
    for diff, grp in df_filled.groupby("difficulty"):
        print(f"  {diff:<8} n={len(grp)}  "
              f"Relevance={grp['relevance_1_5'].mean():.2f}  "
              f"Grounded={grp['grounded_0_1'].mean()*100:.0f}%")

    # Save markdown summary
    md = f"""# Generation Evaluation Summary
## Book RAG Assistant — NLP Project 2026

**Evaluated:** {n} queries (manual rubric, 1 annotator)

| Метрика | Значение |
|---------|---------|
| Avg Relevance (1–5) | **{avg_rel:.2f}** |
| Grounded (ответ подтверждён BookCard) | **{pct_grnd:.0f}%** |
| Citation OK (цитаты корректны) | **{pct_cite:.0f}%** |
| No Hallucination | **{pct_no_hal:.0f}%** |

### По сложности запросов
"""
    for diff, grp in df_filled.groupby("difficulty"):
        md += f"- **{diff}** (n={len(grp)}): Relevance={grp['relevance_1_5'].mean():.2f}, Grounded={grp['grounded_0_1'].mean()*100:.0f}%\n"

    md += "\n### Детали по запросам\n\n"
    cols = ["query_id","query","relevance_1_5","grounded_0_1","citation_ok_0_1","hallucination_0_1","notes"]
    sub = df_filled[cols]
    header = "| " + " | ".join(cols) + " |"
    sep    = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows_md = [header, sep]
    for _, r in sub.iterrows():
        rows_md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md += "\n".join(rows_md)

    OUT_PATH.write_text(md, encoding="utf-8")
    print(f"\n💾 Summary saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
