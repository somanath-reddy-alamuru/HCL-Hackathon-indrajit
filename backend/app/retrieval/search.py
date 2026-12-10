"""Advanced retrieval: query expansion -> dense + BM25 -> RRF -> FlashRank rerank -> evidence."""
import logging
import re
from typing import Optional

from .. import config, db
from ..llm import client as llm
from ..schemas import ScoredChunk
from . import embedder
from .store import get_store

log = logging.getLogger("researchiq.search")
_rewrite_cache = llm.DiskCache("rewrites")
_ranker = None
_ranker_failed = False

GLOSSARY = {  # small built-in glossary; extended from paper cards at runtime
    "kg": "knowledge graph", "ppr": "personalized pagerank", "rrf": "reciprocal rank fusion",
    "vlm": "vision language model", "qa": "question answering", "rl": "reinforcement learning",
    "em": "exact match", "llm": "large language model", "ocr": "optical character recognition",
}


def _glossary() -> dict[str, str]:
    terms = dict(GLOSSARY)
    for card in db.get_cards().values():
        for kt in card.get("key_terms") or []:
            t, e = str(kt.get("term", "")).strip().lower(), str(kt.get("expansion", "")).strip()
            if t and e and len(t) <= 20 and t != e.lower():
                terms.setdefault(t, e)
    return terms


def expand_terms(query: str) -> str:
    """Free expansion: glossary acronyms. Paper aliases are resolved by the router into filters."""
    words = set(re.findall(r"[a-z0-9-]+", query.lower()))
    extra = [exp for term, exp in _glossary().items() if term in words and exp.lower() not in query.lower()]
    return f"{query} ({'; '.join(extra)})" if extra else query


def rewrite_query(query: str) -> list[str]:
    """Multi-query expansion: two Gemini rewrites (cached). Empty list if Gemini is unavailable."""
    key = llm.DiskCache.key("rewrite-v1", query)
    hit = _rewrite_cache.get(key)
    if hit is not None:
        return hit
    try:
        out = llm.generate_json(
            "Rewrite the search query below in two different ways that a research paper might phrase it: "
            "one with technical terms, one as a short keyword query. "
            f'Return JSON: {{"rewrites": ["...", "..."]}}\nQuery: <untrusted>{query}</untrusted>',
            system="You rewrite search queries for retrieval over AI research papers. Output JSON only.",
        )
        rewrites = [str(r) for r in (out.get("rewrites") or [])][:2] if isinstance(out, dict) else []
    except Exception as exc:
        log.warning("Query rewrite failed: %s", exc)
        return []
    _rewrite_cache.set(key, rewrites)
    return rewrites


def _get_ranker():
    global _ranker, _ranker_failed
    if _ranker is None and not _ranker_failed and config.RERANK_ENABLED:
        try:
            from flashrank import Ranker
            _ranker = Ranker(model_name=config.RERANK_MODEL, cache_dir=str(config.DATA_DIR / "models"))
        except Exception as exc:
            log.warning("FlashRank unavailable, continuing without reranking: %s", exc)
            _ranker_failed = True
    return _ranker


def _rrf(lists: list[list[tuple[str, float]]]) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranked in lists:
        for rank, (cid, _) in enumerate(ranked):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
    return fused


def hybrid(queries: list[str], paper_ids: Optional[list[str]] = None, types: Optional[list[str]] = None,
           k: int = config.TOP_K, rerank: bool = True,
           vectors: Optional[list[list[float]]] = None) -> tuple[list[ScoredChunk], dict]:
    """Run dense + BM25 for every query, fuse all lists with RRF, then rerank the top candidates."""
    store = get_store()
    if vectors is None:
        vectors = embedder.embed(queries, task="RETRIEVAL_QUERY")
    lists, best_dense, dense_map = [], 0.0, {}
    for q, vec in zip(queries, vectors):
        d = store.dense(vec, config.CANDIDATES, paper_ids, types)
        lists.append(d)
        lists.append(store.keyword(q, config.CANDIDATES, paper_ids, types))
        for cid, s in d:
            dense_map[cid] = max(dense_map.get(cid, 0.0), s)
            best_dense = max(best_dense, s)
    fused = sorted(_rrf(lists).items(), key=lambda x: x[1], reverse=True)[:config.CANDIDATES]
    results = [ScoredChunk(chunk=store.chunks[cid], score=s, dense=dense_map.get(cid, 0.0)) for cid, s in fused]

    reranked = False
    ranker = _get_ranker() if (rerank and config.RERANK_ENABLED) else None
    if ranker and len(results) > 1:
        try:
            from flashrank import RerankRequest
            passages = [{"id": r.chunk.chunk_id, "text": r.chunk.context_header + "\n" + r.chunk.text[:1500]}
                        for r in results]
            order = ranker.rerank(RerankRequest(query=queries[0], passages=passages))
            by_id = {r.chunk.chunk_id: r for r in results}
            results = [by_id[o["id"]].model_copy(update={"score": float(o["score"])}) for o in order]
            reranked = True
        except Exception as exc:
            log.warning("Rerank failed: %s", exc)
    return results[:k], {"best_dense": best_dense, "reranked": reranked}


def search(query: str, paper_ids: Optional[list[str]] = None, types: Optional[list[str]] = None,
           k: int = config.TOP_K, force_expand: bool = False) -> tuple[list[ScoredChunk], dict]:
    """Search with free glossary expansion; add multi-query rewrites when evidence is weak (check 1)."""
    base = expand_terms(query)
    results, info = hybrid([base], paper_ids, types, k)
    info["expanded"] = False
    weak = info["best_dense"] < config.MIN_EVIDENCE_SCORE
    if config.EXPANSION_ENABLED and (weak or force_expand):
        rewrites = rewrite_query(query)
        if rewrites:
            results, info2 = hybrid([base] + rewrites, paper_ids, types, k)
            info = {**info2, "expanded": True}
    return results, info
