# 📚 Book RAG Assistant

**RAG-based book recommendation system** that suggests the most relevant books from a personal Russian PDF library, with grounded evidence (snippets, tags, summaries).

## 📈 Results (Final)

### Retrieval Metrics — 60 queries, 50 books

| Metric | Top-K | MMR |
|--------|-------|-----|
| **Recall@5** | **0.877** | 0.863 |
| **Recall@10** | **0.925** | 0.886 |
| **MRR** | **0.784** | 0.779 |

### A/B: Embedding Model Comparison

| Model | Recall@5 | Recall@10 | MRR |
|-------|----------|-----------|-----|
| MiniLM-L12 (baseline) | 0.755 | 0.831 | 0.673 |
| **multilingual-E5-large** | **0.877** | **0.925** | **0.784** |
| Δ improvement | **+12.2%** | **+9.4%** | **+11.1%** |

### Recall@5 by Category

| Category | Recall@5 | MRR |
|----------|----------|-----|
| biography, business, communication, habits, finance | 1.00 | 1.00 |
| self-help, psychology, productivity | 0.80–0.92 | 0.71–0.78 |
| philosophy (Атлант parts compete) | 0.67 | 0.32 |
| influence (abstract query) | 0.00 | 0.00 |

---

## 🏗️ Architecture

```
User Query → E5-large Embedding → FAISS Retrieval (Top-K / MMR)
           → BookCards Context → LLM (GPT-4o-mini / Gemini)
           → Grounded Recommendation with Evidence
```

### Offline Pipeline (one-time)
1. **Extract** — PDF → raw text (`pypdf`) with Unicode normalization for Cyrillic
2. **Clean** — fix hyphenation, remove repeated headers/footers, normalize whitespace
3. **Chunk** — split into ~1000-word overlapping chunks (overlap=120 words)
4. **Micro-summarize** — per-chunk LLM summaries + keywords + evidence snippets (parallel, 5 workers)
5. **Section-summarize** — group 10 micro-summaries → section-level key points
6. **BookCard** — final per-book structured JSON (summary, tags, audience, evidence, key_takeaways)
7. **Index** — embed BookCards with `multilingual-E5-large` → FAISS inner-product index

### Online (Streamlit)
- User query → embed → top-K or MMR retrieval → LLM generates grounded recommendations
- Toggle: baseline vs improved prompt, top-K count, MMR on/off

---

## 🚀 Quick Start

### 1. Setup
```bash
# Clone & install
git clone https://github.com/Merey27/nlp-rag-book-recommender.git
cd nlp-rag-book-recommender
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Configure API key
echo "OPENAI_API_KEY=your_key_here" > .env
# or: echo "GOOGLE_API_KEY=your_key_here" > .env
```

### 2. Add PDFs
```bash
mkdir -p local_pdfs
# Copy your PDFs matching filenames in books_registry.csv
```

### 3. Run Pipeline
```bash
# All 50 books
python -m pipeline.run_all --books $(seq 1 50 | tr '\n' ' ')

# Or specific books
python -m pipeline.run_all --books 1 2 3

# Step-by-step
python -m pipeline.extract
python -m pipeline.clean
python -m pipeline.chunk
python -m pipeline.summarize --step all
python -m pipeline.index
```

### 4. Launch App
```bash
python -m streamlit run app/main.py
```

### 5. Evaluate
```bash
# Retrieval metrics (Recall@K, MRR)
python -m eval.evaluate

# A/B: compare embedding models
python -m eval.ab_embeddings

# Diversity: Top-K vs MMR
python -m eval.diversity_analysis

# Generate all charts
python -m eval.plot_results
```

---

## 📁 Project Structure

```
├── app/
│   ├── main.py             # Streamlit UI
│   └── engine.py           # RAG recommendation engine
├── pipeline/
│   ├── config.py           # Paths & model config (E5-large, FAISS)
│   ├── extract.py          # Step A: PDF → text (Unicode-aware)
│   ├── clean.py            # Step B: text cleaning
│   ├── chunk.py            # Step C: chunking (1000w / 120w overlap)
│   ├── summarize.py        # Steps D-F: hierarchical LLM summarization
│   ├── index.py            # Step G: E5-large + FAISS index
│   └── run_all.py          # Master pipeline runner
├── prompts/                # LLM prompt templates (baseline / improved)
├── eval/
│   ├── queries.csv         # 60 test queries with gold book IDs
│   ├── evaluate.py         # Recall@K, MRR, Top-K vs MMR
│   ├── ab_embeddings.py    # A/B embedding model comparison
│   ├── diversity_analysis.py # ILS + unique genres: Top-K vs MMR
│   └── plot_results.py     # Generate evaluation charts
├── results/
│   ├── figures/            # Charts (PNG)
│   │   ├── recall_by_category.png
│   │   ├── topk_vs_mmr.png
│   │   ├── topk_vs_mmr_diversity.png
│   │   ├── ab_model_comparison.png
│   │   ├── recall_curve.png
│   │   └── recall_by_difficulty.png
│   ├── ab_embeddings.json
│   ├── retrieval_evaluation.json
│   ├── diversity_analysis.md
│   └── metrics_per_query.csv
├── artifacts/
│   ├── bookcards.json          # All 50 BookCards (GPT-4o-mini generated)
│   ├── index/                  # FAISS index (dim=1024, 50 vectors)
│   │   ├── faiss.index
│   │   ├── id_mapping.pkl
│   │   └── metadata.json
│   ├── text_raw/1.txt          # Sample: raw extracted PDF text
│   ├── text_clean/1.txt        # Sample: cleaned text
│   ├── chunks/1.jsonl          # Sample: chunked text
│   ├── micro_summaries/1.jsonl # Sample: per-chunk LLM summaries
│   └── section_summaries/1.json# Sample: section-level summaries
├── local_pdfs/             # Place your PDF files here (gitignored)
├── books_registry.csv      # 50 books metadata
├── requirements.txt
└── .gitignore
```

---

## 📊 Evaluation Methodology

| Metric | Description |
|--------|-------------|
| **Recall@K** | Fraction of relevant books found in top-K results |
| **MRR** | Mean Reciprocal Rank — how high the first relevant book ranks |
| **ILS** | Intra-List Similarity — diversity within the retrieved list (↓ = more diverse) |
| **Groundedness** | Manual: is the answer supported by actual BookCard evidence? |

**Configurations compared:**
- Prompt: baseline vs improved
- Retrieval: Top-K vs MMR (Maximal Marginal Relevance)
- Embedding: MiniLM-L12 vs **multilingual-E5-large** ✅

---

## 📖 Dataset

**50 Russian non-fiction books** across 10+ genres:
- Self-help, Psychology, Business, Finance, Management, Philosophy, Biography
- Notable: Батырев trilogy, Айн Рэнд trilogy, Брэнсон (2 books), Кийосаки (3 books), Трейси (5 books)

## 🔑 Requirements

- Python 3.11+
- OpenAI API key **or** Google Gemini API key
- Russian PDF books (not included, copyright)
- ~3GB disk for `multilingual-E5-large` model cache

## 📝 License

Academic project — NLP Course 2026.
