"""
Generate LLM responses for 10 representative queries and save for manual evaluation.

Saves to: results/generation_eval_raw.json  (responses)
          results/generation_eval_rubric.csv (to fill in manually)

Usage:
    python -m eval.generate_for_eval
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine import RecommendationEngine

OUT_RAW    = Path("results/generation_eval_raw.json")
OUT_RUBRIC = Path("results/generation_eval_rubric.csv")

# 10 queries selected to cover: easy/medium/hard, unique/competing books
EVAL_QUERIES = [
    # easy — unique answer expected
    {"query_id": "G01", "query": "Хочу книгу про утренние ритуалы и привычки успешных людей",
     "expected_book": "Магия утра (кн. 2)", "difficulty": "easy", "category": "habits"},

    {"query_id": "G02", "query": "Биография основателя Nike про путь предпринимателя",
     "expected_book": "Продай или продадут тебе... нет, История Nike (кн. 27)",
     "difficulty": "easy", "category": "biography"},

    {"query_id": "G03", "query": "Книга про личные финансы и управление деньгами",
     "expected_book": "Богатый папа бедный папа (кн. 15)", "difficulty": "easy", "category": "finance"},

    # medium — some competition
    {"query_id": "G04", "query": "Хочу понять психологию влияния и как люди принимают решения под давлением",
     "expected_book": "Психология влияния — Чалдини (кн. 25)", "difficulty": "medium", "category": "influence"},

    {"query_id": "G05", "query": "Книга про менеджмент и управление командой от практика",
     "expected_book": "Батырев — 45 татуировок менеджера (кн. 22)", "difficulty": "medium", "category": "management"},

    {"query_id": "G06", "query": "Что почитать человеку который хочет изменить свою жизнь",
     "expected_book": "self-help (кн. 1, 2, 7, 21...)", "difficulty": "medium", "category": "self-help"},

    # hard — competing books
    {"query_id": "G07", "query": "Философский роман про свободу индивидуализм и капитализм",
     "expected_book": "Атлант расправил плечи ч.1 (кн. 3)", "difficulty": "hard", "category": "philosophy"},

    {"query_id": "G08", "query": "Книга Батырева про опыт менеджера или продавца",
     "expected_book": "Батырев кн. 22 или 23", "difficulty": "hard", "category": "management"},

    # cross-category
    {"query_id": "G09", "query": "Хочу прочитать что-то вдохновляющее про бизнес и предпринимательство",
     "expected_book": "Брэнсон / Батырев / Nike...", "difficulty": "medium", "category": "business"},

    {"query_id": "G10", "query": "Как стать эффективнее и достигать целей несмотря на препятствия",
     "expected_book": "self-help / habits", "difficulty": "hard", "category": "mixed"},
]

RUBRIC_HEADER = (
    "query_id,query,expected_book,difficulty,category,"
    "relevance_1_5,grounded_0_1,citation_ok_0_1,hallucination_0_1,"
    "notes\n"
)

RUBRIC_LEGEND = """
# Рубрика для ручной оценки generation:
#
# relevance_1_5    : Насколько рекомендованная книга релевантна запросу?
#                    1=совсем нет, 3=частично, 5=точное попадание
#
# grounded_0_1     : Все утверждения в ответе подтверждены BookCard-ом?
#                    0=есть выдуманные факты, 1=всё grounded
#
# citation_ok_0_1  : Цитаты/evidence реальны и правильно атрибутированы?
#                    0=нет цитат или неверные, 1=корректные цитаты
#
# hallucination_0_1: Есть ли выдуманные факты (несуществующие главы, идеи)?
#                    0=есть галлюцинации, 1=нет (1 — хорошо!)
#
# Заполни CSV после просмотра каждого ответа в Streamlit или в generation_eval_raw.json
"""


def main():
    print("Loading engine (may take ~30s for E5-large)...")
    engine = RecommendationEngine()

    raw_results = []
    rubric_rows = [RUBRIC_LEGEND, RUBRIC_HEADER]

    for q in EVAL_QUERIES:
        print(f"\n[{q['query_id']}] {q['query'][:65]}...")
        try:
            result = engine.recommend(
                query=q["query"],
                prompt_type="improved",
                top_k=5,
                use_mmr=False,
            )
            top_books = [
                {"book_id": b["book_id"], "title": b.get("title",""), "score": round(b["retrieval_score"], 4)}
                for b in result["retrieved_books"][:3]
            ]
            print(f"  Top-1: [{top_books[0]['book_id']}] {top_books[0]['title']}")
            print(f"  Answer preview: {result['answer'][:120]}...")

            raw_results.append({
                **q,
                "top_3_retrieved": top_books,
                "answer": result["answer"],
            })

            # CSV row — empty scores for manual fill
            rubric_rows.append(
                f"{q['query_id']},\"{q['query']}\",\"{q['expected_book']}\","
                f"{q['difficulty']},{q['category']},,,,,"
                "\n"
            )

        except Exception as e:
            print(f"  ERROR: {e}")
            raw_results.append({**q, "error": str(e)})

    # Save
    OUT_RAW.parent.mkdir(exist_ok=True)
    OUT_RAW.write_text(json.dumps(raw_results, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_RUBRIC.write_text("".join(rubric_rows), encoding="utf-8")

    print(f"\n✅ Responses saved to: {OUT_RAW}")
    print(f"✅ Rubric template:    {OUT_RUBRIC}")
    print(f"\n📝 Next step: open {OUT_RUBRIC} and fill in the 4 score columns manually.")
    print(f"   You can read full answers from {OUT_RAW}")


if __name__ == "__main__":
    main()
