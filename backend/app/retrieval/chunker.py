"""Page- and section-bounded chunking (~500 tokens, ~80 overlap) with contextual headers."""
from .. import config
from ..ingest.parse import PageText
from ..llm.guard import is_suspicious
from ..schemas import Chunk


def make_header(paper_id: str, short_title: str, section: str, page: int, objective: str = "") -> str:
    header = f"[{paper_id} {short_title} | {section or 'Body'} | p.{page}]"
    if objective:
        header += f" Paper goal: {objective[:160]}"
    return header


def _windows(words: list[str]) -> list[list[str]]:
    size, overlap = config.CHUNK_WORDS, config.CHUNK_OVERLAP_WORDS
    if len(words) <= size:
        return [words]
    out, start = [], 0
    while start < len(words):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def chunk_pages(paper_id: str, short_title: str, pages: list[PageText], objective: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    for pt in pages:
        n = 0
        pending: list[tuple[str, list[str]]] = []
        # Merge tiny blocks on the same page into their neighbour; a new section starts a new chunk otherwise.
        for section, text in pt.blocks:
            words = text.split()
            if not words:
                continue
            if pending and (len(words) < 25 or len(pending[-1][1]) < 25):
                pending[-1] = (pending[-1][0], pending[-1][1] + words)
            else:
                pending.append((section, words))
        for section, words in pending:
            for win in _windows(words):
                body = " ".join(win)
                chunks.append(Chunk(
                    chunk_id=f"{paper_id}-p{pt.page}-c{n}", paper_id=paper_id, page=pt.page, section=section,
                    type="text", text=body,
                    context_header=make_header(paper_id, short_title, section, pt.page, objective),
                    ocr=pt.ocr, suspicious=is_suspicious(body),
                ))
                n += 1
    return chunks
