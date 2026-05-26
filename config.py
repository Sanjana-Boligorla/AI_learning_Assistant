"""
config.py — Central configuration for the Smart Learning Assistant.
Reads from environment variables (via .env file).
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# ── Vector DB ─────────────────────────────────────────────────
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "learning_assistant")

# ── Retrieval ─────────────────────────────────────────────────
TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "3"))
HYBRID_ALPHA: float = float(os.getenv("HYBRID_ALPHA", "0.5"))  # 0=BM25, 1=semantic

# ── Reviewer / Self-Correction ────────────────────────────────
MIN_QUALITY_SCORE: float = float(os.getenv("MIN_QUALITY_SCORE", "0.6"))
MAX_CORRECTION_RETRIES: int = int(os.getenv("MAX_CORRECTION_RETRIES", "2"))

# ── Logging ───────────────────────────────────────────────────
LOG_DIR: str = os.getenv("LOG_DIR", "./logs")

# ── Validation ────────────────────────────────────────────────
def validate_config() -> None:
    """Raise early if critical config is missing."""
    if not OPENAI_API_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
