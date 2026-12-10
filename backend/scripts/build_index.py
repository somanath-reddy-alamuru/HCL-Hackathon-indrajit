"""Download the catalogue PDFs (never committed) and index them.
Run locally once with GEMINI_API_KEY set; the cache/ folder it fills lets Render rebuild with no Gemini calls.

    python -m scripts.build_index            # download missing PDFs, index papers not yet indexed
    python -m scripts.build_index --force    # re-index everything
"""
import argparse
import csv
import logging
import time
import urllib.request

from app import config, db
from app.ingest.pipeline import ingest_paper
from app.llm import client as llm
from app.main import load_catalogue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_index")


def download(url: str, dest) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ResearchIQ/1.0 (hackathon research tool)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            dest.write_bytes(data)
            log.info("Downloaded %s", dest.name)
            return True
        except Exception as exc:
            log.warning("Download failed for %s (attempt %d): %s", url, attempt + 1, exc)
            time.sleep(3 * (attempt + 1))
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-index papers that are already indexed")
    args = parser.parse_args()

    with open(config.CATALOGUE_PATH, newline="", encoding="utf-8") as fh:
        urls = {r["paper_id"]: r["pdf_url"] for r in csv.DictReader(fh)}

    for paper in load_catalogue():
        db.upsert_paper(paper)
        current = db.get_paper(paper.paper_id)
        if current and current.status == "indexed" and not args.force:
            log.info("%s already indexed", paper.paper_id)
            continue
        pdf = config.PAPERS_DIR / paper.filename
        if not download(urls[paper.paper_id], pdf):
            db.set_paper_status(paper.paper_id, "failed", "PDF could not be downloaded")
            continue
        log.info("Indexing %s %s", paper.paper_id, paper.title[:60])
        ingest_paper(paper, pdf)
        if llm.daily_limit_hit():
            db.set_paper_status(paper.paper_id, "failed", "Gemini daily quota reached during indexing")
            log.error("Gemini daily quota reached while indexing %s. Stopping; rerun build_index after the "
                      "quota resets or with another key. Finished papers are kept.", paper.paper_id)
            break
        status = db.get_paper(paper.paper_id)
        log.info("%s -> %s %s", paper.paper_id, status.status, status.error or "")

    ok = sum(p.status == "indexed" for p in db.list_papers())
    log.info("Done: %d papers indexed", ok)

    if llm.daily_limit_hit():
        return
    # Download the small reranker model now, so the server does not fetch it on its first question.
    from app.retrieval import search
    search._get_ranker()


if __name__ == "__main__":
    main()