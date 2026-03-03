"""
Shared configuration and path constants for the pipeline.
"""

from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Input paths ───────────────────────────────────────────────────────
LOCAL_PDFS_DIR = PROJECT_ROOT / "local_pdfs"
BOOKS_REGISTRY = PROJECT_ROOT / "books_registry.csv"

# ── Artifact output paths ────────────────────────────────────────────
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TEXT_RAW_DIR = ARTIFACTS_DIR / "text_raw"
TEXT_CLEAN_DIR = ARTIFACTS_DIR / "text_clean"
CHUNKS_DIR = ARTIFACTS_DIR / "chunks"
MICRO_SUMMARIES_DIR = ARTIFACTS_DIR / "micro_summaries"
SECTION_SUMMARIES_DIR = ARTIFACTS_DIR / "section_summaries"
BOOKCARDS_PATH = ARTIFACTS_DIR / "bookcards.json"
INDEX_DIR = ARTIFACTS_DIR / "index"

# ── Prompts ───────────────────────────────────────────────────────────
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# ── Eval ──────────────────────────────────────────────────────────────
EVAL_DIR = PROJECT_ROOT / "eval"

# ── Pipeline parameters ──────────────────────────────────────────────
CHUNK_SIZE_WORDS = 1000
CHUNK_OVERLAP_WORDS = 120
MICRO_SUMMARIES_PER_SECTION = 10  # group 8-12 micro-summaries per section

# ── Embedding model ──────────────────────────────────────────────────
# A/B test result: E5-large beats MiniLM by +12% MRR, +11.7% Recall@5
EMBEDDING_MODEL_NAME  = "intfloat/multilingual-e5-large"
EMBEDDING_DIMENSION   = 1024  # E5-large output dim
E5_QUERY_PREFIX   = "query: "    # required prefix for queries at search time
E5_PASSAGE_PREFIX = "passage: "  # required prefix for passages at index time

# ── Retrieval defaults ────────────────────────────────────────────────
DEFAULT_TOP_K = 10
MMR_LAMBDA = 0.7  # diversity vs relevance trade-off for MMR


def ensure_dirs():
    """Create all artifact directories if they don't exist."""
    for d in [
        TEXT_RAW_DIR,
        TEXT_CLEAN_DIR,
        CHUNKS_DIR,
        MICRO_SUMMARIES_DIR,
        SECTION_SUMMARIES_DIR,
        INDEX_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
