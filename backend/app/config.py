"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR.parent / ".env")
load_dotenv(BACKEND_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


# --- Gemini -----------------------------------------------------------------
GEMINI_API_KEY = _env("GEMINI_API_KEY", "")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-flash-latest")
EMBED_MODEL = _env("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(_env("EMBED_DIM", "768"))
GEMINI_MIN_INTERVAL = float(_env("GEMINI_MIN_INTERVAL", "4"))  # seconds between calls (free tier)

# --- Paths --------------------------------------------------------------------
DATA_DIR = Path(_env("DATA_DIR", str(BACKEND_DIR / "data")))
PAPERS_DIR = DATA_DIR / "papers"
FIGURES_DIR = DATA_DIR / "figures"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "researchiq.db"
CACHE_DIR = BACKEND_DIR / "cache"            # committed: LLM outputs + embeddings, no paper PDFs
CATALOGUE_PATH = BACKEND_DIR / "papers" / "catalogue.csv"
OVERRIDES_PATH = BACKEND_DIR / "papers" / "figure_overrides.json"
EVAL_DIR = BACKEND_DIR / "eval"

for _d in (DATA_DIR, PAPERS_DIR, FIGURES_DIR, CHROMA_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Upload limits ---------------------------------------------------------------
MAX_UPLOAD_MB = int(_env("MAX_UPLOAD_MB", "30"))
MAX_PAGES = int(_env("MAX_PAGES", "80"))

# --- Chunking --------------------------------------------------------------------
CHUNK_WORDS = int(_env("CHUNK_WORDS", "380"))       # ~500 tokens
CHUNK_OVERLAP_WORDS = int(_env("CHUNK_OVERLAP_WORDS", "60"))  # ~80 tokens

# --- Retrieval -------------------------------------------------------------------
TOP_K = int(_env("TOP_K", "8"))
CANDIDATES = int(_env("CANDIDATES", "20"))
RRF_K = 60
RERANK_ENABLED = _env("RERANK_ENABLED", "true").lower() == "true"
RERANK_MODEL = _env("RERANK_MODEL", "ms-marco-TinyBERT-L-2-v2")
EXPANSION_ENABLED = _env("EXPANSION_ENABLED", "true").lower() == "true"
MIN_EVIDENCE_SCORE = float(_env("MIN_EVIDENCE_SCORE", "0.45"))  # check 1: best dense cosine

# --- Verification ----------------------------------------------------------------
QUOTE_MATCH_MIN = int(_env("QUOTE_MATCH_MIN", "85"))       # rapidfuzz partial_ratio
CLAIM_SIM_MIN = float(_env("CLAIM_SIM_MIN", "0.60"))       # claim vs quote cosine

# --- API -------------------------------------------------------------------------
ALLOWED_ORIGINS = [o.strip() for o in _env("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]


def llm_configured() -> bool:
    return bool(GEMINI_API_KEY)
