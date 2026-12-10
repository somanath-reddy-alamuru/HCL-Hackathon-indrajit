"""Vector store (Chroma, persistent) + keyword index (BM25, rebuilt in memory from SQLite)."""
import re
import threading
from typing import Optional

import chromadb
from rank_bm25 import BM25Okapi

from .. import config, db
from ..schemas import Chunk

_STOP = set("a an the of and or to in on for with by is are was were be as at from that this these those it its "
            "which what how why does do did into than then their there can could would should".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Store:
    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR),
                                                 settings=chromadb.Settings(anonymized_telemetry=False))
        self.col = self._client.get_or_create_collection("chunks", metadata={"hnsw:space": "cosine"},
                                                         embedding_function=None)
        self._lock = threading.Lock()
        self.chunks: dict[str, Chunk] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[str] = []
        self.reload()

    # ----- writes -----
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for start in range(0, len(chunks), 200):
            part, vecs = chunks[start:start + 200], vectors[start:start + 200]
            self.col.upsert(
                ids=[c.chunk_id for c in part], embeddings=vecs,
                documents=[c.context_header + "\n" + c.text for c in part],
                metadatas=[{"paper_id": c.paper_id, "page": c.page, "type": c.type,
                            "figure_id": c.figure_id or ""} for c in part],
            )

    def delete_paper(self, paper_id: str) -> None:
        self.col.delete(where={"paper_id": paper_id})

    def reload(self) -> None:
        """Rebuild the in-memory chunk map and BM25 index from SQLite (indexed papers only)."""
        with self._lock:
            chunks = db.all_chunks()
            self.chunks = {c.chunk_id: c for c in chunks}
            self._bm25_ids = [c.chunk_id for c in chunks]
            corpus = [tokenize(c.context_header + " " + c.text) for c in chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None

    # ----- reads -----
    @staticmethod
    def _where(paper_ids: Optional[list[str]], types: Optional[list[str]]):
        conds = []
        if paper_ids:
            conds.append({"paper_id": {"$in": paper_ids}})
        if types:
            conds.append({"type": {"$in": types}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def dense(self, qvec: list[float], n: int, paper_ids=None, types=None) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        res = self.col.query(query_embeddings=[qvec], n_results=min(n, max(1, len(self.chunks))),
                             where=self._where(paper_ids, types), include=["distances"])
        ids, dists = res["ids"][0], res["distances"][0]
        return [(i, 1.0 - d) for i, d in zip(ids, dists) if i in self.chunks]

    def keyword(self, query: str, n: int, paper_ids=None, types=None) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            c = self.chunks[self._bm25_ids[i]]
            if paper_ids and c.paper_id not in paper_ids:
                continue
            if types and c.type not in types:
                continue
            out.append((c.chunk_id, float(scores[i])))
            if len(out) >= n:
                break
        return out


_store: Optional[Store] = None


def get_store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store
