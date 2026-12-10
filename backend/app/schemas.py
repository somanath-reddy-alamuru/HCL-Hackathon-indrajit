"""Shared data contracts. Frozen first; every module and the frontend code against these."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

Route = Literal["lookup", "compare", "visual", "synthesis", "clarify", "not_in_collection"]
Status = Literal[
    "answered", "insufficient_evidence", "needs_clarification",
    "not_in_collection", "generation_unavailable",
]
ClaimKind = Literal["from_paper", "ai_interpretation", "ai_suggestion"]


# ---------- ingestion / storage ----------
class Paper(BaseModel):
    paper_id: str
    title: str
    authors: str = ""
    year: str = ""
    source_site: str = ""
    identifier: str = ""
    licence: str = ""
    filename: str = ""
    aliases: list[str] = []
    num_pages: int = 0
    status: str = "pending"          # pending | processing | indexed | failed
    error: Optional[str] = None
    chunks: int = 0
    figures: int = 0


class Chunk(BaseModel):
    chunk_id: str
    paper_id: str
    page: int
    section: str = ""
    type: Literal["text", "table", "figure"] = "text"
    text: str
    context_header: str = ""
    ocr: bool = False
    suspicious: bool = False
    figure_id: Optional[str] = None


class Figure(BaseModel):
    figure_id: str
    paper_id: str
    kind: Literal["figure", "table"]
    number: int
    page: int
    caption: str
    image_path: str
    linked_chunk_ids: list[str] = []
    linked_text: str = ""
    vision_summary: str = ""
    legible: bool = True
    crop_mode: str = "crop"          # crop | full_page | override
    table_markdown: str = ""


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float                     # final rank score (RRF or rerank)
    dense: float = 0.0               # cosine similarity to the query


# ---------- answers ----------
class Citation(BaseModel):
    evidence_id: str
    chunk_id: str
    paper_id: str
    paper_title: str
    page: int
    section: str = ""
    figure_id: Optional[str] = None
    quote: str = ""
    excerpt: str = ""


class Claim(BaseModel):
    text: str
    kind: ClaimKind = "from_paper"
    citations: list[Citation] = []
    verified: bool = False
    note: str = ""


class AnswerSection(BaseModel):
    title: str
    claims: list[Claim] = []


class CompareCell(BaseModel):
    paper_id: str
    claim: Optional[Claim] = None


class CompareRow(BaseModel):
    aspect: str
    cells: list[CompareCell]


class CompareTable(BaseModel):
    papers: list[dict]
    rows: list[CompareRow]


class EvidenceItem(BaseModel):
    evidence_id: str
    chunk_id: str
    paper_id: str
    paper_title: str
    page: int
    section: str = ""
    type: str = "text"
    figure_id: Optional[str] = None
    text: str
    score: float = 0.0
    suspicious: bool = False


class Checks(BaseModel):
    best_score: float = 0.0
    expanded: bool = False
    reranked: bool = False
    claims_total: int = 0
    claims_dropped: int = 0
    regenerated: bool = False


class AskResponse(BaseModel):
    question: str
    route: Route
    status: Status
    sections: list[AnswerSection] = []
    table: Optional[CompareTable] = None
    missing_info: str = ""
    options: list[str] = []
    evidence: list[EvidenceItem] = []
    figure_ids: list[str] = []
    warnings: list[str] = []
    checks: Checks = Field(default_factory=Checks)
    latency_ms: int = 0


# ---------- requests ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    paper_ids: Optional[list[str]] = None


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=2, max_length=4)
    aspects: Optional[list[str]] = None


class SynthesisRequest(BaseModel):
    focus: Optional[str] = Field(default=None, max_length=500)
    paper_ids: Optional[list[str]] = None
