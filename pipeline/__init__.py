"""
Pipeline package — offline processing for Book RAG Assistant.

Modules:
    extract   — PDF text extraction (Step A)
    clean     — Text cleaning (Step B)
    chunk     — Text chunking (Step C)
    summarize — Micro/section/book-level summarization (Steps D-F)
    index     — Embedding + FAISS indexing (Step 6)
    config    — Shared configuration and paths
"""
