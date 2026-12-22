"""Turn text into vectors (embeddings).

Two backends, chosen by your .env:

1. Local (default, nothing to set up): fastembed runs a small open model on
   your CPU. The first run downloads it (about 70 MB).
2. Any OpenAI-compatible embeddings API (Ollama, OpenAI): set EMBED_BASE_URL,
   EMBED_API_KEY and EMBED_MODEL in .env. See .env.example.
"""

import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

# Keep downloaded models in the repo's (git-ignored) .cache folder, and hide a
# harmless Windows warning about symlinks.
CACHE_DIR = REPO_ROOT / ".cache" / "fastembed"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL")
EMBED_MODEL = os.getenv("EMBED_MODEL") or (
    "nomic-embed-text" if EMBED_BASE_URL else "BAAI/bge-small-en-v1.5"
)

_local_model = None


def embed(texts: list[str]) -> np.ndarray:
    """Return one vector per text, as a (len(texts), dimensions) array."""
    if EMBED_BASE_URL:
        from openai import OpenAI

        client = OpenAI(base_url=EMBED_BASE_URL, api_key=os.getenv("EMBED_API_KEY", "none"))
        response = client.embeddings.create(model=EMBED_MODEL, input=texts)
        return np.array([item.embedding for item in response.data])

    global _local_model
    if _local_model is None:
        from fastembed import TextEmbedding

        _local_model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=str(CACHE_DIR))
    return np.array(list(_local_model.embed(texts)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How closely two vectors point the same way: 1 = same direction, 0 = unrelated."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
