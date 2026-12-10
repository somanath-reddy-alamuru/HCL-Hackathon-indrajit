"""gemini-embedding-001 with a committed disk cache (keyed by text hash, so no paper text is stored)."""
import logging

import numpy as np

from .. import config
from ..llm import client as llm

log = logging.getLogger("researchiq.embed")
_cache = llm.DiskCache("embeddings")
BATCH = 50


def _embed_batch(texts: list[str], task: str) -> list[list[float]]:
    from google.genai import types
    client = llm.get_client()
    cfg = types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM)
    resp = llm.call_with_retry(lambda: client.models.embed_content(
        model=config.EMBED_MODEL, contents=texts, config=cfg))
    return [list(e.values) for e in resp.embeddings]


def _normalise(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr)) or 1.0
    return (arr / norm).round(6).tolist()


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embed texts, reusing cached vectors. Vectors are L2-normalised (cosine = dot product)."""
    keys = [llm.DiskCache.key(config.EMBED_MODEL, config.EMBED_DIM, task, t) for t in texts]
    out: list = [_cache.get(k) for k in keys]
    missing = [i for i, v in enumerate(out) if v is None]
    for start in range(0, len(missing), BATCH):
        idx = missing[start:start + BATCH]
        vectors = _embed_batch([texts[i][:8000] for i in idx], task)
        for i, vec in zip(idx, vectors):
            out[i] = _normalise(vec)
            _cache.data[keys[i]] = out[i]
        _cache.set(keys[idx[-1]], out[idx[-1]])  # persist the batch
    return out


def embed_query(text: str) -> list[float]:
    return embed([text], task="RETRIEVAL_QUERY")[0]


def cosine(a: list[float], b: list[float]) -> float:
    return float(np.dot(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))
