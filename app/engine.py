"""
Online RAG recommendation engine.

Loads the prebuilt FAISS index + BookCards, retrieves top-k matches,
and generates grounded recommendations using an LLM.
"""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.config import BOOKCARDS_PATH, PROMPTS_DIR
from pipeline.index import load_index, retrieve_top_k, retrieve_mmr


class RecommendationEngine:
    """
    Main recommendation engine.

    Usage:
        engine = RecommendationEngine()
        answer = engine.recommend("Хочу книгу про привычки", prompt_type="improved")
    """

    def __init__(self):
        # Load index
        self.index, self.book_ids, self.model = load_index()

        # Load BookCards as dict keyed by book_id
        bookcards = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))
        self.bookcards = {c["book_id"]: c for c in bookcards}

        # Load prompts
        self.prompts = {
            "baseline": (PROMPTS_DIR / "baseline.md").read_text(encoding="utf-8"),
            "improved": (PROMPTS_DIR / "improved.md").read_text(encoding="utf-8"),
        }

        # Initialize LLM
        self.llm = self._init_llm()

    def _init_llm(self):
        """Get LLM callable."""
        gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if gemini_key:
            import google.generativeai as genai

            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel("gemini-2.0-flash")
            return lambda prompt: model.generate_content(prompt).text

        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            from openai import OpenAI

            client = OpenAI(api_key=openai_key)

            def call(prompt):
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                )
                return resp.choices[0].message.content

            return call

        raise RuntimeError("No LLM API key found. Set GOOGLE_API_KEY or OPENAI_API_KEY.")

    def recommend(
        self,
        query: str,
        prompt_type: str = "improved",
        top_k: int = 10,
        use_mmr: bool = False,
    ) -> dict:
        """
        Generate recommendations for a user query.

        Returns:
            {
                "answer": str,           # LLM-generated recommendation text
                "retrieved_books": [...], # list of retrieved BookCards with scores
                "prompt_used": str,       # "baseline" or "improved"
                "top_k": int,
                "mmr": bool,
            }
        """
        # Retrieve
        if use_mmr:
            retrieval = retrieve_mmr(query, self.index, self.book_ids, self.model, top_k=top_k)
        else:
            retrieval = retrieve_top_k(query, self.index, self.book_ids, self.model, top_k=top_k)

        # Build context from BookCards
        retrieved_cards = []
        context_parts = []
        for r in retrieval:
            card = self.bookcards.get(r["book_id"])
            if card:
                card_with_score = {**card, "retrieval_score": r["score"]}
                retrieved_cards.append(card_with_score)

                # Format card for prompt context
                card_text = self._format_card_for_context(card)
                context_parts.append(card_text)

        context = "\n\n---\n\n".join(context_parts)

        # Build prompt
        prompt_template = self.prompts.get(prompt_type, self.prompts["improved"])
        prompt = prompt_template.replace("{context}", context).replace("{query}", query)

        # Generate
        answer = self.llm(prompt)

        return {
            "answer": answer,
            "retrieved_books": retrieved_cards,
            "prompt_used": prompt_type,
            "top_k": top_k,
            "mmr": use_mmr,
        }

    def _format_card_for_context(self, card: dict) -> str:
        """Format a BookCard for inclusion in the LLM prompt context."""
        parts = [
            f"📖 **{card.get('title', 'N/A')}** — {card.get('author', 'N/A')}",
            f"Жанр: {card.get('genre', 'N/A')}",
        ]

        if card.get("summary_long"):
            parts.append(f"Описание: {card['summary_long']}")

        if card.get("tags"):
            parts.append(f"Теги: {', '.join(card['tags'])}")

        if card.get("key_takeaways"):
            parts.append("Ключевые идеи:")
            for t in card["key_takeaways"]:
                parts.append(f"  • {t}")

        if card.get("audience"):
            parts.append(f"Для кого: {card['audience']}")

        if card.get("when_not_recommended"):
            parts.append("Не подойдёт, если:")
            for w in card["when_not_recommended"]:
                parts.append(f"  • {w}")

        if card.get("evidence_snippets"):
            parts.append("Цитаты:")
            for s in card["evidence_snippets"]:
                text = s if isinstance(s, str) else s.get("text", "")
                parts.append(f'  > "{text}"')

        return "\n".join(parts)
