import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# --- LLM (Ollama, local) ---
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Embeddings ---
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- Vector store (Chroma, local persistent client) ---
CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "storage" / "chroma"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "vtp_rag_baseline")

# --- Retrieval config (baseline RAG) ---
# Hybrid search = vector (Chroma) + BM25 keyword search, fused with Reciprocal Rank Fusion (RRF).
# Kept intentionally simple: no learned re-ranker, no query planning.
HYBRID_SEARCH = os.getenv("HYBRID_SEARCH", "true").lower() == "true"
RRF_K = int(os.getenv("RRF_K", "60"))  # standard RRF constant, controls how much low ranks are discounted

# --- Logging config ---
# Every question/answer round is appended as one JSON line here.
LOG_PATH = os.getenv("LOG_PATH", str(BASE_DIR / "logs" / "interactions.jsonl"))

# =====================================================================
# Memory-OS-lite settings (Phase 1 scope, see Problem Statement §4)
# =====================================================================

# --- Metadata store (SQLite, local file, no server needed) ---
SQLITE_PATH = os.getenv("SQLITE_PATH", str(BASE_DIR / "storage" / "memcubes.db"))

# --- Dedup / conflict detection ---
# Cosine distance in Chroma with hnsw:space=cosine is 1 - cosine_similarity.
# A near-zero distance means (almost) identical content.
NEAR_DUP_DISTANCE = float(os.getenv("NEAR_DUP_DISTANCE", "0.05"))

# --- Simplified lifecycle (Problem Statement §4: "kich hoat/luu tru nguoi + TTL") ---
DEFAULT_TTL_DAYS = int(os.getenv("DEFAULT_TTL_DAYS", "180"))  # None-able per-memcube override

# --- Hot/cold tiering heuristics (rule-based, no ML — deliberately simple) ---
HOT_USAGE_THRESHOLD = int(os.getenv("HOT_USAGE_THRESHOLD", "3"))   # >= this many hits -> hot
HOT_RECENCY_DAYS = int(os.getenv("HOT_RECENCY_DAYS", "14"))        # ...and used within N days
COLD_AFTER_DAYS = int(os.getenv("COLD_AFTER_DAYS", "30"))          # unused for N days -> cold_archived

# --- Answer cache (stand-in for "activation memory reuse" at the API level) ---
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "256"))
