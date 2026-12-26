"""Every setting of Ask My Docs in one place.

Values come from your .env (see .env.example). Command-line options in
app.py and scorecard.py override the defaults below.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env")

# Where things live
DATA_DIR = REPO_ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
CATALOG = DATA_DIR / "metadata" / "catalog.json"  # department, status, date per file (Day 9)
ARCHIVE_DIR = DATA_DIR / "archive"  # old versions of documents (Day 9)
TABLES_DIR = DATA_DIR / "tables"  # documents with tables: HTML, Markdown and PDF (Day 19)
IMAGES_DIR = DATA_DIR / "images"  # a document full of images, and the images (Day 20)
CACHE_DIR = REPO_ROOT / ".cache"
CHROMA_DIR = CACHE_DIR / "chroma"  # the vector database (Day 8)

# The LLM (Day 1)
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY", "none")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
# Day 29: a server can't wait 10 minutes (the OpenAI SDK's default) for an LLM that hangs
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))      # seconds per attempt
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))  # the SDK retries failed connections

# The embedding model (Day 3)
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "none")
EMBED_MODEL = os.getenv("EMBED_MODEL") or ("nomic-embed-text" if EMBED_BASE_URL else "BAAI/bge-small-en-v1.5")

# Retrieval defaults, chosen with the Day 6 scorecard
CHUNKER = "recursive-500"
TOP_K = 3
MIN_SCORE = 0.0  # 0 = off. See the Day 7 README for why it's off.
MIN_RELEVANCE = None  # reranker-score gate, None = off. -9 is safe with --query rewrite (Day 15 README)

# The prompt (Days 2, 15, 16): v0 to v3, see prompt.py
PROMPT = "v3"

# The reranker (Day 11): a small cross-encoder that runs locally
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = 10  # how many chunks the first stage hands to the reranker (20 until v2.4: Day 26 measured 10 as good)
