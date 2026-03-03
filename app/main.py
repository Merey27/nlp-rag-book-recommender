"""
📚 Book RAG Assistant — Streamlit UI

Run:
    streamlit run app/main.py
"""

import json
import sys
import os

import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.config import BOOKCARDS_PATH, INDEX_DIR


# ── Page setup ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="📚 Book RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #888;
        margin-bottom: 2rem;
    }
    .book-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }
    .score-badge {
        background: #667eea;
        color: white;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
    }
    .evidence-block {
        background: #f0f2f6;
        border-left: 3px solid #764ba2;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-style: italic;
    }
    .stTextArea textarea {
        font-size: 1.05rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Настройки")

prompt_type = st.sidebar.radio(
    "Тип промпта",
    ["improved", "baseline"],
    index=0,
    format_func=lambda x: "✨ Улучшенный" if x == "improved" else "📝 Базовый",
)

top_k = st.sidebar.slider("Top-K (количество кандидатов)", 3, 20, 10)

use_mmr = st.sidebar.toggle("MMR (разнообразие)", value=False)

st.sidebar.markdown("---")

# Show library stats
if BOOKCARDS_PATH.exists():
    bookcards = json.loads(BOOKCARDS_PATH.read_text(encoding="utf-8"))
    st.sidebar.metric("📚 Книг в библиотеке", len(bookcards))

    genres = set(c.get("genre", "") for c in bookcards)
    st.sidebar.metric("🏷️ Жанров", len(genres))

    index_exists = (INDEX_DIR / "faiss.index").exists()
    st.sidebar.metric("🔍 Индекс", "✅ Готов" if index_exists else "❌ Не найден")
else:
    st.sidebar.warning("BookCards не найдены. Запустите pipeline.")


# ── Main content ─────────────────────────────────────────────────────

st.markdown('<p class="main-header">📚 Book RAG Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Умный помощник по подбору книг из вашей библиотеки</p>',
    unsafe_allow_html=True,
)

# Query input
query = st.text_area(
    "🔍 Что вы хотите почитать?",
    placeholder="Например: Хочу книгу про управление временем и продуктивность",
    height=100,
    key="query_input",
)

col1, col2 = st.columns([1, 5])
with col1:
    search_button = st.button("🚀 Найти", type="primary", use_container_width=True)


# ── Process query ────────────────────────────────────────────────────

if search_button and query.strip():
    # Check prerequisites
    if not BOOKCARDS_PATH.exists() or not (INDEX_DIR / "faiss.index").exists():
        st.error(
            "⚠️ Индекс или BookCards не найдены. "
            "Сначала запустите pipeline: `python -m pipeline.run_all --books 001 005 025`"
        )
    else:
        with st.spinner("🔮 Ищу лучшие книги для вас..."):
            try:
                from app.engine import RecommendationEngine

                # Cache the engine in session state
                if "engine" not in st.session_state:
                    st.session_state.engine = RecommendationEngine()

                engine = st.session_state.engine
                result = engine.recommend(
                    query=query.strip(),
                    prompt_type=prompt_type,
                    top_k=top_k,
                    use_mmr=use_mmr,
                )

                # ── Display answer ───────────────────────────────────
                st.markdown("## 💡 Рекомендации")
                st.markdown(result["answer"])

                # ── Sources / Evidence ───────────────────────────────
                st.markdown("---")
                st.markdown("## 📑 Источники / Evidence")

                retrieved = result["retrieved_books"]
                if retrieved:
                    for i, card in enumerate(retrieved):
                        with st.expander(
                            f"📖 {card.get('title', 'N/A')} — {card.get('author', 'N/A')} "
                            f"(score: {card.get('retrieval_score', 0):.4f})"
                        ):
                            cols = st.columns([2, 1])
                            with cols[0]:
                                st.markdown(f"**Жанр:** {card.get('genre', 'N/A')}")

                                if card.get("summary_short"):
                                    st.markdown(f"**Краткое описание:** {card['summary_short']}")

                                if card.get("tags"):
                                    tags_str = " ".join(
                                        f"`{t}`" for t in card["tags"][:10]
                                    )
                                    st.markdown(f"**Теги:** {tags_str}")

                            with cols[1]:
                                if card.get("audience"):
                                    st.info(f"👤 **Для кого:** {card['audience']}")

                            if card.get("key_takeaways"):
                                st.markdown("**Ключевые идеи:**")
                                for t in card["key_takeaways"]:
                                    st.markdown(f"- {t}")

                            if card.get("evidence_snippets"):
                                st.markdown("**Цитаты из книги:**")
                                for s in card["evidence_snippets"]:
                                    text = s if isinstance(s, str) else s.get("text", "")
                                    st.markdown(
                                        f'<div class="evidence-block">📌 {text}</div>',
                                        unsafe_allow_html=True,
                                    )

                # ── Config used ──────────────────────────────────────
                st.markdown("---")
                with st.expander("⚙️ Параметры запроса"):
                    st.json({
                        "prompt_type": result["prompt_used"],
                        "top_k": result["top_k"],
                        "mmr": result["mmr"],
                        "num_retrieved": len(result["retrieved_books"]),
                    })

            except FileNotFoundError as e:
                st.error(f"⚠️ {e}")
            except Exception as e:
                st.error(f"❌ Ошибка: {e}")

elif search_button:
    st.warning("Пожалуйста, введите запрос.")

# ── Footer ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #999; font-size: 0.85rem;">'
    "📚 Book RAG Assistant | NLP Project 2026"
    "</div>",
    unsafe_allow_html=True,
)
