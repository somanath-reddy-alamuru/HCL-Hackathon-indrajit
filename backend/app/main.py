"""FastAPI application: papers, figures, ask, compare, synthesis, evaluation results."""
import csv
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager

import pymupdf
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import config, db, pipeline
from .ingest.pipeline import ingest_paper
from .ingest.validate import InvalidUpload, validate_pdf_bytes
from .retrieval.store import get_store
from .schemas import AskRequest, AskResponse, CompareRequest, Figure, Paper, SynthesisRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("researchiq.api")

@asynccontextmanager
async def lifespan(_: FastAPI):
    startup()
    yield


app = FastAPI(title="ResearchIQ API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


def load_catalogue() -> list[Paper]:
    if not config.CATALOGUE_PATH.exists():
        return []
    with open(config.CATALOGUE_PATH, newline="", encoding="utf-8") as fh:
        return [Paper(paper_id=r["paper_id"], title=r["title"], authors=r["authors"], year=r["year"],
                      source_site=r["source_site"], identifier=r["identifier"], licence=r["licence"],
                      filename=r["filename"], aliases=[a.strip() for a in r["aliases"].split(";") if a.strip()])
                for r in csv.DictReader(fh)]


def startup() -> None:
    for p in load_catalogue():
        db.upsert_paper(p)
    get_store()  # loads Chroma + builds BM25
    log.info("ResearchIQ ready: %d papers indexed", sum(p.status == "indexed" for p in db.list_papers()))


@app.exception_handler(InvalidUpload)
async def invalid_upload(_: Request, exc: InvalidUpload):
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    rid = uuid.uuid4().hex[:8]
    log.exception("Unhandled error %s on %s", rid, request.url.path)
    return JSONResponse(status_code=500, content={"error": {
        "code": "internal_error", "message": "Something went wrong. Please try again.", "request_id": rid}})


# ---------------------------------------------------------------- health
@app.get("/api/health")
def health():
    papers = db.list_papers()
    return {"status": "ok", "llm_configured": config.llm_configured(), "model": config.GEMINI_MODEL,
            "papers_indexed": sum(p.status == "indexed" for p in papers), "papers_total": len(papers),
            "rerank_enabled": config.RERANK_ENABLED}


# ---------------------------------------------------------------- papers
@app.get("/api/papers", response_model=list[Paper])
def list_papers():
    return db.list_papers()


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1])
    return stem[:120] or "upload.pdf"


@app.post("/api/papers", status_code=202)
async def upload_papers(background: BackgroundTasks, files: list[UploadFile] = File(...)):
    if len(files) > 10:
        raise InvalidUpload("too_many_files", "Upload at most 10 PDFs at a time.")
    catalogue = {p.filename: p for p in load_catalogue()}
    jobs = []
    for f in files:
        data = await f.read()
        pages = validate_pdf_bytes(f.filename or "", data)
        name = _safe_name(f.filename or "upload.pdf")
        path = config.PAPERS_DIR / name
        path.write_bytes(data)
        paper = catalogue.get(name)
        if paper is None:
            existing = next((p for p in db.list_papers() if p.filename == name), None)
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                meta_title = (doc.metadata or {}).get("title") or ""
            paper = existing or Paper(paper_id=db.next_paper_id(), title=meta_title or name[:-4],
                                      source_site="Uploaded", filename=name)
        paper.num_pages = pages
        db.upsert_paper(paper)
        db.set_paper_status(paper.paper_id, "pending", None, pages)
        background.add_task(ingest_paper, paper, path)
        jobs.append({"paper_id": paper.paper_id, "status": "pending", "filename": name})
    return {"jobs": jobs}


@app.get("/api/papers/{paper_id}/figures", response_model=list[Figure])
def paper_figures(paper_id: str):
    if not db.get_paper(paper_id):
        raise HTTPException(404, "Paper not found")
    return db.list_figures(paper_id)


@app.get("/api/papers/{paper_id}/card")
def paper_card(paper_id: str):
    return db.get_cards([paper_id]).get(paper_id, {})


@app.get("/api/figures/{figure_id}/image")
def figure_image(figure_id: str):
    fig = db.get_figure(figure_id)
    if not fig:
        raise HTTPException(404, "Figure not found")
    path = config.FIGURES_DIR / fig.image_path
    if not path.exists():
        raise HTTPException(404, "Image not available")
    return FileResponse(path, media_type="image/png")


@app.get("/api/papers/{paper_id}/pages/{page}/image")
def page_image(paper_id: str, page: int):
    paper = db.get_paper(paper_id)
    if not paper or not paper.filename:
        raise HTTPException(404, "Paper not found")
    pdf = config.PAPERS_DIR / paper.filename
    if not pdf.exists() or page < 1:
        raise HTTPException(404, "Page not available")
    out = config.DATA_DIR / "pages" / f"{paper_id}-p{page}.png"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        with pymupdf.open(str(pdf)) as doc:
            if page > doc.page_count:
                raise HTTPException(404, "Page not available")
            doc[page - 1].get_pixmap(dpi=110).save(str(out))
    return FileResponse(out, media_type="image/png")


# ---------------------------------------------------------------- questions
@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return pipeline.ask(req.question.strip(), req.paper_ids)


@app.post("/api/compare", response_model=AskResponse)
def compare(req: CompareRequest):
    return pipeline.compare(req.paper_ids, req.aspects)


@app.post("/api/synthesis", response_model=AskResponse)
def synthesis(req: SynthesisRequest):
    return pipeline.synthesis(req.focus, req.paper_ids)


# ---------------------------------------------------------------- evaluation
@app.get("/api/eval/results")
def eval_results():
    path = config.EVAL_DIR / "results.json"
    if not path.exists():
        return {"available": False}
    return {"available": True, **json.loads(path.read_text())}
