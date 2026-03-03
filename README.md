# 📚 Book RAG Assistant

**RAG-based book recommendation system** that suggests the most relevant books from a personal Russian PDF library, with grounded evidence (snippets, tags, summaries).

## 📈 Results (Final)

### Retrieval Metrics — 40 queries, 25 books

| Metric | Top-K | MMR |
|--------|-------|-----|
| **Recall@5** | **0.875** | 0.863 |
| **Recall@10** | **0.942** | 0.913 |
| **MRR** | 0.846 | **0.860** |

### A/B: Embedding Model Comparison

| Model | Recall@5 | Recall@10 | MRR |
|-------|----------|-----------|-----|
| MiniLM-L12 (baseline) | 0.758 | 0.921 | 0.726 |
| **multilingual-E5-large** | **0.875** | **0.942** | **0.846** |
| Δ improvement | **+11.7%** | **+2.1%** | **+12.0%** |

### Recall@5 by Category

| Category | Recall@5 | MRR |
|----------|----------|-----|
| biography, business, communication, habits | 1.00 | 1.00 |
| finance, psychology, productivity | 0.85–1.00 | 0.80–1.00 |
| philosophy (3 Atlant parts compete) | 0.78 | 0.56 |
| self-help (7 similar books) | 0.63 | 0.56 |

---

## 🏗️ Architecture

```
User Query → E5-large Embedding → FAISS Retrieval (Top-K / MMR)
           → BookCards Context → LLM (Gemini / GPT-4o-mini)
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
git clone <repo-url> && cd book-rag-assistant
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env: add GOOGLE_API_KEY or OPENAI_API_KEY
```

### 2. Add PDFs
```bash
mkdir -p local_pdfs
# Copy PDFs matching filenames in books_registry.csv
```

### 3. Run Pipeline
```bash
# All 25 books (with parallel summarization)
python -m pipeline.run_all --books 1 2 3 ... 25

# Or step-by-step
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

# Generate charts for report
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
│   ├── queries.csv         # 40 test queries with gold book IDs
│   ├── evaluate.py         # Recall@K, MRR, Top-K vs MMR
│   ├── ab_embeddings.py    # A/B embedding model comparison
│   └── plot_results.py     # Generate evaluation charts
├── results/
│   ├── figures/            # Charts (PNG)
│   ├── ab_embeddings.json  # A/B test results
│   └── metrics_per_query.csv
├── books_registry.csv      # 25 books metadata
├── requirements.txt
└── .gitignore
```

---

## 📊 Evaluation Methodology

| Metric | Description |
|--------|-------------|
| **Recall@K** | Fraction of relevant books found in top-K results |
| **MRR** | Mean Reciprocal Rank — how high the first relevant book ranks |
| **Groundedness** | Manual: is the answer supported by actual BookCard evidence? |

**Configurations compared:**
- Prompt: baseline vs improved
- Retrieval: Top-K vs MMR (Maximal Marginal Relevance)
- Embedding: MiniLM-L12 vs **multilingual-E5-large** ✅

---

## 📖 Dataset

**25 Russian non-fiction books** across 7+ genres:
- Self-help, Psychology, Business, Finance, Management, Philosophy, Biography
- Notable: Батырев trilogy (3 books), Айн Рэнд trilogy (Atlas Shrugged parts 1-3), Брэнсон (2 books)

## 🔑 Requirements

- Python 3.11+
- Google Gemini API key **or** OpenAI API key
- Russian PDF books (not included, copyright)
- ~3GB disk for `multilingual-E5-large` model cache

## 📝 License

Academic project — NLP Course 2026.
