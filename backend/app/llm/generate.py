"""Grounded generation prompts for each route. Gemini returns JSON claims with evidence IDs and quotes."""
from typing import Optional

from ..schemas import EvidenceItem, Figure, ScoredChunk
from . import client as llm
from .guard import SYSTEM_RULES, evidence_block, wrap_untrusted

CLAIM_SHAPE = ('{"text": "one sentence", "evidence_id": "E3", '
               '"quote": "5-30 words copied EXACTLY from that evidence", "kind": "from_paper"}')

CITE_RULES = (
    "Citation rules: every claim cites exactly one evidence_id from the evidence list. The quote must be copied "
    "word for word from that evidence passage (no paraphrase). Never cite evidence that does not support the claim. "
    "Do not use outside knowledge."
)


def build_evidence(results: list[ScoredChunk], titles: dict[str, str], start: int = 1) -> list[EvidenceItem]:
    items = []
    for i, r in enumerate(results, start=start):
        c = r.chunk
        items.append(EvidenceItem(
            evidence_id=f"E{i}", chunk_id=c.chunk_id, paper_id=c.paper_id, paper_title=titles.get(c.paper_id, ""),
            page=c.page, section=c.section, type=c.type, figure_id=c.figure_id, text=c.text,
            score=round(r.score, 4), suspicious=c.suspicious,
        ))
    return items


def render_evidence(items: list[EvidenceItem]) -> str:
    return "\n\n".join(
        evidence_block(e.evidence_id, f"[{e.paper_id} {e.paper_title} | {e.section} | page {e.page}]",
                       e.text, e.suspicious) for e in items)


def answer_lookup(question: str, evidence: list[EvidenceItem], feedback: str = "") -> dict:
    prompt = (
        f"Question: {wrap_untrusted(question)}\n\nEvidence:\n{render_evidence(evidence)}\n\n"
        "Answer the question using ONLY the evidence. Give 2-6 claims; for a multi-paper question cover each "
        "relevant paper. If the evidence only partly answers, answer what is supported and describe the rest in "
        "missing_info. Set sufficient=false only when no evidence is relevant.\n"
        f"{CITE_RULES}\n{feedback}\n"
        f'Return JSON: {{"sufficient": true, "missing_info": "", "claims": [{CLAIM_SHAPE}]}}'
    )
    return llm.generate_json(prompt, SYSTEM_RULES)


def answer_visual(question: str, figure: Figure, evidence: list[EvidenceItem], image: bytes,
                  feedback: str = "") -> dict:
    prompt = (
        f"Question: {wrap_untrusted(question)}\n\nThe attached image is {figure.kind} {figure.number} of paper "
        f"{figure.paper_id} (page {figure.page}). Evidence (caption, table text and the paper's own discussion):\n"
        f"{render_evidence(evidence)}\n\n"
        "Explain the visual to answer the question: for a diagram, its components and flow; for a chart, the axes, "
        "legend, trend and key points; for a table, what the rows/columns compare and the main result. Connect it "
        "to the paper's text where the evidence allows.\n"
        "Claims about what you SEE in the image: kind=\"ai_interpretation\", evidence_id = the figure's evidence id, "
        "quote may be empty. Claims taken from the caption or text: kind=\"from_paper\" with an exact quote. "
        "If the image is unreadable, blurred or does not match the caption, set legible=false and say what cannot "
        f"be read; never guess values you cannot read.\n{CITE_RULES}\n{feedback}\n"
        f'Return JSON: {{"legible": true, "sufficient": true, "missing_info": "", "claims": [{CLAIM_SHAPE}]}}'
    )
    return llm.generate_json(prompt, SYSTEM_RULES, images=[image])


def answer_compare(papers: list[dict], aspects: list[str], evidence: list[EvidenceItem],
                   with_figures_note: str = "", feedback: str = "") -> dict:
    names = ", ".join(f"{p['paper_id']} ({p['title']})" for p in papers)
    prompt = (
        f"Compare these papers: {names}.\nAspects: {', '.join(aspects)}.\n\nEvidence:\n{render_evidence(evidence)}\n"
        f"{with_figures_note}\n"
        "For every aspect and every paper write one cell. If the evidence does not cover it, set text to "
        "\"Not reported in the retrieved evidence\" and evidence_id to \"\". Then list similarities, differences, "
        "trade-offs and limitations as claims. If reported results use different benchmarks or settings, say so in "
        f"comparability_note.\n{CITE_RULES}\n{feedback}\n"
        'Return JSON: {"rows": [{"aspect": "objective", "cells": [{"paper_id": "P01", "text": "", '
        '"evidence_id": "E1", "quote": ""}]}], '
        f'"similarities": [{CLAIM_SHAPE}], "differences": [], "trade_offs": [], "limitations": [], '
        '"comparability_note": ""}'
    )
    return llm.generate_json(prompt, SYSTEM_RULES)


def answer_synthesis(focus: Optional[str], cards_text: str, evidence: list[EvidenceItem],
                     feedback: str = "") -> dict:
    ask = f"Focus question: {wrap_untrusted(focus)}\n" if focus else ""
    prompt = (
        f"{ask}Paper summaries (context only, NOT citable):\n{wrap_untrusted(cards_text)}\n\n"
        f"Citable evidence:\n{render_evidence(evidence)}\n\n"
        "Write a literature synthesis across the collection: main themes and how approaches differ, recurring "
        "limitations, inconsistent or conflicting claims (cite both sides as separate claims), and exactly three "
        "research gaps or follow-up directions. Themes, limitations and inconsistencies are kind \"from_paper\" "
        "with exact quotes. Gaps are kind \"ai_suggestion\": cite the evidence that motivates each gap.\n"
        f"{CITE_RULES}\n{feedback}\n"
        f'Return JSON: {{"sufficient": true, "missing_info": "", "themes": [{CLAIM_SHAPE}], '
        '"recurring_limitations": [], "inconsistencies": [], "gaps": []}'
    )
    return llm.generate_json(prompt, SYSTEM_RULES)
