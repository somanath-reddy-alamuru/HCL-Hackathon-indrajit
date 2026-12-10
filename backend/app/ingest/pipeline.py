"""Ingestion orchestrator: parse -> paper card -> chunks -> figures/tables -> embeddings -> index."""
import logging
import re
from pathlib import Path

import pymupdf

from .. import config, db
from ..llm.guard import is_suspicious
from ..retrieval import embedder
from ..retrieval.chunker import chunk_pages, make_header
from ..retrieval.store import get_store
from ..schemas import Chunk, Figure, Paper
from .cards import paper_card, vision_summary
from .figures import extract_visuals
from .parse import parse_pdf

log = logging.getLogger("researchiq.ingest")


def short_title(title: str) -> str:
    return title.split(":")[0].strip()[:40] or title[:40]


def _mention_regex(kind: str, number: int) -> re.Pattern:
    word = r"(?:Table|Tab\.)" if kind == "table" else r"(?:Figure|Fig\.)"
    return re.compile(rf"\b{word}\s*{number}(?![0-9])", re.I)


def ingest_paper(paper: Paper, pdf_path: Path) -> None:
    """Process one PDF end to end. Sets status 'indexed' or 'failed' (with a plain reason)."""
    pid = paper.paper_id
    db.set_paper_status(pid, "processing")
    try:
        if not config.llm_configured():
            raise RuntimeError("GEMINI_API_KEY is not set, so embeddings cannot be created.")
        with pymupdf.open(str(pdf_path)) as doc:
            num_pages = doc.page_count
        pages = parse_pdf(str(pdf_path))
        st = short_title(paper.title)

        card = paper_card(pid, paper.title, [(p.page, "\n".join(t for _, t in p.blocks)) for p in pages])
        objective = (card.get("objective") or {}).get("text", "") if card else ""

        chunks = chunk_pages(pid, st, pages, objective)
        if not chunks:
            raise RuntimeError("No text could be extracted from this PDF.")

        visuals = extract_visuals(str(pdf_path), pid)
        figure_chunks: list[Chunk] = []
        figures: list[Figure] = []
        for v in visuals:
            rx = _mention_regex(v.kind, v.number)
            linked = [c for c in chunks if rx.search(c.text)][:4]
            linked_text = " … ".join(
                c.text[max(0, m.start() - 160): m.end() + 240] for c in linked if (m := rx.search(c.text))
            )[:1500]
            summary, legible = vision_summary(config.FIGURES_DIR / v.image_path, v.caption, v.kind)
            fig_id = f"{pid}-{'T' if v.kind == 'table' else 'F'}{v.number}"
            fig = Figure(figure_id=fig_id, paper_id=pid, kind=v.kind, number=v.number, page=v.page,
                         caption=v.caption, image_path=v.image_path, linked_chunk_ids=[c.chunk_id for c in linked],
                         linked_text=linked_text, vision_summary=summary, legible=legible,
                         crop_mode=v.crop_mode, table_markdown=v.table_markdown)
            figures.append(fig)
            label = f"{'Table' if v.kind == 'table' else 'Figure'} {v.number}"
            body = f"{label} caption: {v.caption}"
            if v.table_markdown:
                body += f"\nTable content:\n{v.table_markdown[:2000]}"
            if summary:
                body += f"\nAI description of the image: {summary}"
            if linked_text:
                body += f"\nWhere the text discusses {label}: {linked_text}"
            figure_chunks.append(Chunk(
                chunk_id=f"{fig_id}-card", paper_id=pid, page=v.page, section=label, type=v.kind, text=body,
                context_header=make_header(pid, st, label, v.page, objective),
                suspicious=is_suspicious(body), figure_id=fig_id,
            ))

        all_chunks = chunks + figure_chunks
        vectors = embedder.embed([c.context_header + "\n" + c.text for c in all_chunks])

        store = get_store()
        store.delete_paper(pid)
        db.clear_paper_content(pid)
        db.add_chunks(all_chunks)
        for f in figures:
            db.add_figure(f)
        if card:
            db.save_card(pid, card)
        store.add(all_chunks, vectors)
        db.set_paper_status(pid, "indexed", None, num_pages)
        store.reload()
        log.info("Indexed %s: %d chunks, %d figures/tables", pid, len(chunks), len(figures))
    except Exception as exc:
        log.exception("Ingestion failed for %s", pid)
        db.set_paper_status(pid, "failed", str(exc)[:300])
