"""Turn text into vectors (Day 3).

Local fastembed model by default; any OpenAI-compatible embeddings API if
EMBED_BASE_URL is set in .env.
"""

import os

import numpy as np

from . import config

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_local_model = None


def embed(texts: list[str]) -> np.ndarray:
    """Return one vector per text, as a (len(texts), dimensions) array."""
    if config.EMBED_BASE_URL:
        from openai import OpenAI

        client = OpenAI(base_url=config.EMBED_BASE_URL, api_key=config.EMBED_API_KEY)
        response = client.embeddings.create(model=config.EMBED_MODEL, input=texts)
        return np.array([item.embedding for item in response.data])

    global _local_model
    if _local_model is None:
        from fastembed import TextEmbedding

        _local_model = TextEmbedding(model_name=config.EMBED_MODEL, cache_dir=str(config.CACHE_DIR / "fastembed"))
    return np.array(list(_local_model.embed(texts)))


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1, so cosine similarity is a dot product."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
