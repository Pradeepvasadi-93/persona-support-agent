"""
config.py — Central configuration for the Persona-Adaptive Support Agent.
Modify thresholds, model names, and chunking settings here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API ───────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

# ─── Models ────────────────────────────────────────────────────────────────────
GENERATION_MODEL: str = "models/gemini-2.5-flash"
EMBEDDING_MODEL: str = "gemini-embedding-001"

# ─── RAG / Vector DB ───────────────────────────────────────────────────────────
CHROMA_DB_DIR: str = "./chroma_db"
COLLECTION_NAME: str = "support_kb"
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
TOP_K_RESULTS: int = 3

# ─── Escalation ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: float = 0.45          # Cosine-similarity floor before escalation
FRUSTRATION_TURN_LIMIT: int = 3             # Consecutive frustrated turns before escalation

SENSITIVE_KEYWORDS: list[str] = [
    "refund", "billing", "charge", "lawsuit", "legal",
    "cancel account", "account deletion", "dispute",
    "fraud", "unauthorized charge", "duplicate charge",
]

# ─── Data directory ────────────────────────────────────────────────────────────
DATA_DIR: str = "./data"
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".pdf")
