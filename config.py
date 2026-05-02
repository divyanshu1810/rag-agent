"""
config.py — Central configuration for the Agentic RAG system.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Cohere ────────────────────────────────────────────────────────────────────
COHERE_API_KEY: str = os.getenv("COHERE_API_KEY", "")
COHERE_CHAT_MODEL: str = "command-r-plus-08-2024"   # pinned; 'command-r-plus' was removed Sep 2025
COHERE_EMBED_MODEL: str = "embed-english-v3.0"      # 1024-dim embeddings
COHERE_RERANK_MODEL: str = "rerank-english-v3.0"    # reranker

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR: str = "./chroma_db"
KB_COLLECTION: str = "knowledge_base"               # internal FAQs / docs
EXT_COLLECTION: str = "external_docs"               # PDFs / S3 mock

# ── Retrieval ─────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 600
CHUNK_OVERLAP: int = 80
TOP_K_RETRIEVAL: int = 8       # initial retrieval per source
TOP_K_RERANK: int = 5          # after reranking
MIN_RELEVANCE_SCORE: float = 0.35
COVERAGE_THRESHOLD: float = 0.60   # min score to skip re-retrieval

# ── Orchestrator ──────────────────────────────────────────────────────────────
MAX_ITERATIONS: int = 2        # max refinement loops

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_AGENT_STEPS: bool = True

if not COHERE_API_KEY:
    raise EnvironmentError(
        "COHERE_API_KEY is not set. "
        "Create a .env file with COHERE_API_KEY=<your_key> or export it."
    )
