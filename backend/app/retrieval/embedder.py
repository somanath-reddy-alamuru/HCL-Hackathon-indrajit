"""gemini-embedding-001 with a committed disk cache (keyed by text hash, so no paper text is stored)."""
import logging
import os
import re
import threading
import time
from collections import deque

import numpy as np

from .. import config
from ..llm import client as llm

log = logging.getLogger("researchiq.embed")
_cache = llm.DiskCache("embeddings")
BATCH = 20                                              # texts per request
TPM_BUDGET = int(os.getenv("EMBED_TPM", "24000"))       # free tier allows 30,000 tokens/minute
MAX_QUOTA_WAITS = 6

_window: deque = deque()                                # (time, tokens) sent in the last 60 s
_window_lock = threading.Lock()


def _tokens(text: str) -> int:
    return len(text) // 4 + 8                          # rough estimate, errs high


def _reserve(tokens: int) -> None:
    """Block until sending `tokens` keeps the last 60 seconds under the budget."""
    while True:
        with _window_lock:
            now = time.time()
            while _window and now - _window[0][0] > 60:
                _window.popleft()
            used = sum(t for _, t in _window)
            if used + tokens <= TPM_BUDGET or not _window:
                _window.append((now, tokens))
                return
            wait = 60 - (now - _window[0][0]) + 0.5
        log.info("Embedding quota: waiting %.0fs", wait)
        time.sleep(wait)


def _retry_after(message: str) -> float:
    m = re.search(r"retry in ([0-9.]+)s", message) or re.search(r"retryDelay'?: '?([0-9.]+)s", message)
    return float(m.group(1)) + 2 if m else 60.0


def _embed_batch(texts: list[str], task: str) -> list[list[float]]:
    from google.genai import types
    client = llm.get_client()
    cfg = types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM)
    tokens = sum(_tokens(t) for t in texts)
    for attempt in range(MAX_QUOTA_WAITS + 1):
        _reserve(tokens)
        try:
            resp = llm.call_with_retry(lambda: client.models.embed_content(
                model=config.EMBED_MODEL, contents=texts, config=cfg), retries=1)
            return [list(e.values) for e in resp.embeddings]
        except llm.LLMUnavailable as exc:
            msg = str(exc)
            if (("429" not in msg and "RESOURCE_EXHAUSTED" not in msg) or attempt == MAX_QUOTA_WAITS
                    or llm.daily_limit_hit()):
                raise
            wait = _retry_after(msg)
            log.info("Embedding quota hit: waiting %.0fs (try %d/%d)", wait, attempt + 1, MAX_QUOTA_WAITS)
            time.sleep(wait)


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