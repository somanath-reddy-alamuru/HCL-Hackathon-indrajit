"""SQLite records: papers, chunks, figures, paper cards and the Q&A log."""
import json
import sqlite3
import threading
import time
from typing import Optional

from . import config
from .schemas import Chunk, Figure, Paper

_lock = threading.Lock()
_conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row

_conn.executescript(
    """
    CREATE TABLE IF NOT EXISTS papers (
        paper_id TEXT PRIMARY KEY, title TEXT, authors TEXT, year TEXT, source_site TEXT,
        identifier TEXT, licence TEXT, filename TEXT, aliases TEXT, num_pages INTEGER DEFAULT 0,
        status TEXT DEFAULT 'pending', error TEXT
    );
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY, paper_id TEXT REFERENCES papers(paper_id), page INTEGER,
        section TEXT, type TEXT, text TEXT, context_header TEXT, ocr INTEGER, suspicious INTEGER,
        figure_id TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_chunks_paper_page ON chunks(paper_id, page);
    CREATE TABLE IF NOT EXISTS figures (
        figure_id TEXT PRIMARY KEY, paper_id TEXT REFERENCES papers(paper_id), kind TEXT,
        number INTEGER, page INTEGER, caption TEXT, image_path TEXT, linked_chunk_ids TEXT,
        linked_text TEXT, vision_summary TEXT, legible INTEGER, crop_mode TEXT, table_markdown TEXT,
        UNIQUE(paper_id, kind, number)
    );
    CREATE TABLE IF NOT EXISTS paper_cards (paper_id TEXT PRIMARY KEY, card_json TEXT);
    CREATE TABLE IF NOT EXISTS qa_log (
        qa_id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, question TEXT, route TEXT, status TEXT,
        answer_json TEXT, latency_ms INTEGER
    );
    """
)
_conn.commit()


def _exec(sql: str, params: tuple = ()) -> None:
    with _lock:
        _conn.execute(sql, params)
        _conn.commit()


def _query(sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    with _lock:
        return _conn.execute(sql, params).fetchall()


# ---------- papers ----------
def upsert_paper(p: Paper) -> None:
    _exec(
        """INSERT INTO papers (paper_id,title,authors,year,source_site,identifier,licence,filename,aliases,num_pages,status,error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(paper_id) DO UPDATE SET title=excluded.title, authors=excluded.authors, year=excluded.year,
           source_site=excluded.source_site, identifier=excluded.identifier, licence=excluded.licence,
           filename=excluded.filename, aliases=excluded.aliases""",
        (p.paper_id, p.title, p.authors, p.year, p.source_site, p.identifier, p.licence, p.filename,
         json.dumps(p.aliases), p.num_pages, p.status, p.error),
    )


def set_paper_status(paper_id: str, status: str, error: Optional[str] = None, num_pages: Optional[int] = None) -> None:
    if num_pages is None:
        _exec("UPDATE papers SET status=?, error=? WHERE paper_id=?", (status, error, paper_id))
    else:
        _exec("UPDATE papers SET status=?, error=?, num_pages=? WHERE paper_id=?", (status, error, num_pages, paper_id))


def _row_to_paper(r: sqlite3.Row) -> Paper:
    counts = _query(
        "SELECT (SELECT COUNT(*) FROM chunks WHERE paper_id=? AND type='text'),"
        " (SELECT COUNT(*) FROM figures WHERE paper_id=?)", (r["paper_id"], r["paper_id"]))[0]
    return Paper(
        paper_id=r["paper_id"], title=r["title"] or "", authors=r["authors"] or "", year=r["year"] or "",
        source_site=r["source_site"] or "", identifier=r["identifier"] or "", licence=r["licence"] or "",
        filename=r["filename"] or "", aliases=json.loads(r["aliases"] or "[]"), num_pages=r["num_pages"] or 0,
        status=r["status"] or "pending", error=r["error"], chunks=counts[0], figures=counts[1],
    )


def list_papers() -> list[Paper]:
    return [_row_to_paper(r) for r in _query("SELECT * FROM papers ORDER BY paper_id")]


def get_paper(paper_id: str) -> Optional[Paper]:
    rows = _query("SELECT * FROM papers WHERE paper_id=?", (paper_id,))
    return _row_to_paper(rows[0]) if rows else None


def next_paper_id() -> str:
    ids = [r["paper_id"] for r in _query("SELECT paper_id FROM papers")]
    n = 1
    while f"P{n:02d}" in ids:
        n += 1
    return f"P{n:02d}"


def clear_paper_content(paper_id: str) -> None:
    for table in ("chunks", "figures", "paper_cards"):
        _exec(f"DELETE FROM {table} WHERE paper_id=?", (paper_id,))


def delete_paper(paper_id: str) -> None:
    clear_paper_content(paper_id)
    _exec("DELETE FROM papers WHERE paper_id=?", (paper_id,))


# ---------- chunks ----------
def add_chunks(chunks: list[Chunk]) -> None:
    with _lock:
        _conn.executemany(
            "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(c.chunk_id, c.paper_id, c.page, c.section, c.type, c.text, c.context_header,
              int(c.ocr), int(c.suspicious), c.figure_id) for c in chunks],
        )
        _conn.commit()


def _row_to_chunk(r: sqlite3.Row) -> Chunk:
    return Chunk(chunk_id=r["chunk_id"], paper_id=r["paper_id"], page=r["page"], section=r["section"] or "",
                 type=r["type"], text=r["text"], context_header=r["context_header"] or "",
                 ocr=bool(r["ocr"]), suspicious=bool(r["suspicious"]), figure_id=r["figure_id"])


def all_chunks() -> list[Chunk]:
    return [_row_to_chunk(r) for r in _query(
        "SELECT c.* FROM chunks c JOIN papers p ON p.paper_id=c.paper_id WHERE p.status='indexed'")]


def get_chunks(chunk_ids: list[str]) -> list[Chunk]:
    if not chunk_ids:
        return []
    marks = ",".join("?" * len(chunk_ids))
    return [_row_to_chunk(r) for r in _query(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", tuple(chunk_ids))]


def chunks_mentioning(paper_id: str, pattern_words: list[str]) -> list[Chunk]:
    rows = _query("SELECT * FROM chunks WHERE paper_id=? AND type='text'", (paper_id,))
    out = []
    for r in rows:
        low = r["text"].lower()
        if any(w.lower() in low for w in pattern_words):
            out.append(_row_to_chunk(r))
    return out


# ---------- figures ----------
def add_figure(f: Figure) -> None:
    _exec(
        "INSERT OR REPLACE INTO figures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f.figure_id, f.paper_id, f.kind, f.number, f.page, f.caption, f.image_path,
         json.dumps(f.linked_chunk_ids), f.linked_text, f.vision_summary, int(f.legible), f.crop_mode,
         f.table_markdown),
    )


def _row_to_figure(r: sqlite3.Row) -> Figure:
    return Figure(figure_id=r["figure_id"], paper_id=r["paper_id"], kind=r["kind"], number=r["number"],
                  page=r["page"], caption=r["caption"] or "", image_path=r["image_path"] or "",
                  linked_chunk_ids=json.loads(r["linked_chunk_ids"] or "[]"), linked_text=r["linked_text"] or "",
                  vision_summary=r["vision_summary"] or "", legible=bool(r["legible"]),
                  crop_mode=r["crop_mode"] or "crop", table_markdown=r["table_markdown"] or "")


def get_figure(figure_id: str) -> Optional[Figure]:
    rows = _query("SELECT * FROM figures WHERE figure_id=?", (figure_id,))
    return _row_to_figure(rows[0]) if rows else None


def find_figure(paper_id: str, kind: str, number: int) -> Optional[Figure]:
    rows = _query("SELECT * FROM figures WHERE paper_id=? AND kind=? AND number=?", (paper_id, kind, number))
    return _row_to_figure(rows[0]) if rows else None


def list_figures(paper_id: str) -> list[Figure]:
    return [_row_to_figure(r) for r in _query(
        "SELECT * FROM figures WHERE paper_id=? ORDER BY kind, number", (paper_id,))]


# ---------- paper cards ----------
def save_card(paper_id: str, card: dict) -> None:
    _exec("INSERT OR REPLACE INTO paper_cards VALUES (?,?)", (paper_id, json.dumps(card)))


def get_cards(paper_ids: Optional[list[str]] = None) -> dict[str, dict]:
    rows = _query("SELECT * FROM paper_cards")
    cards = {r["paper_id"]: json.loads(r["card_json"]) for r in rows}
    if paper_ids:
        cards = {k: v for k, v in cards.items() if k in paper_ids}
    return cards


# ---------- log ----------
def log_answer(question: str, route: str, status: str, answer_json: str, latency_ms: int) -> None:
    _exec("INSERT INTO qa_log (ts,question,route,status,answer_json,latency_ms) VALUES (?,?,?,?,?,?)",
          (time.time(), question, route, status, answer_json, latency_ms))
