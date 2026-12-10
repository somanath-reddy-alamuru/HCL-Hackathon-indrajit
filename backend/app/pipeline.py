"""Question answering orchestration: route -> retrieve -> check 1 -> generate -> check 2 -> verify -> check 3.
Plain Python on purpose: a fixed sequence with one retry, easy to read and debug."""
import json
import logging
import time
from typing import Optional

from . import config, db
from .llm import generate as gen
from .llm.client import LLMBadOutput, LLMUnavailable
from .llm.guard import is_suspicious, output_leaks
from .llm.verify import feedback_for, verify_aligned, verify_claims
from .retrieval import embedder, search
from .retrieval.router import RouteDecision, route
from .schemas import (AnswerSection, AskResponse, Checks, Claim, CompareCell, CompareRow, CompareTable,
                      EvidenceItem, ScoredChunk)

log = logging.getLogger("researchiq.pipeline")

ASPECTS = {
    "objective": "research problem objective motivation",
    "methodology": "proposed method approach how it works",
    "architecture": "architecture framework overview pipeline components",
    "datasets": "datasets benchmarks used in experiments",
    "evaluation metrics": "evaluation metrics measured",
    "results": "main results performance improvement over baselines",
    "limitations": "limitations weaknesses future work",
}
SUGGESTED_PAIRS = [("GraphRAG", "LightRAG"), ("CoRAG", "Search-R1"), ("VisRAG", "ColPali"), ("HippoRAG", "GraphRAG")]


def _titles() -> dict[str, str]:
    return {p.paper_id: p.title for p in db.list_papers() if p.status == "indexed"}


_NAMES: dict[str, str] = {}


def _short(title: str) -> str:
    """Display name: the paper's first alias (e.g. GraphRAG), else the title before the colon."""
    if not _NAMES or title not in _NAMES:
        for p in db.list_papers():
            _NAMES[p.title] = (p.aliases[0] if p.aliases else p.title.split(":")[0])[:40]
    return _NAMES.get(title, title.split(":")[0][:40])


def _finish(resp: AskResponse, t0: float) -> AskResponse:
    resp.latency_ms = int((time.time() - t0) * 1000)
    try:
        db.log_answer(resp.question, resp.route, resp.status, resp.model_dump_json(), resp.latency_ms)
    except Exception:
        log.exception("could not log answer")
    return resp


def _dedupe(results: list[ScoredChunk]) -> list[ScoredChunk]:
    seen, out = set(), []
    for r in results:
        if r.chunk.chunk_id not in seen:
            seen.add(r.chunk.chunk_id)
            out.append(r)
    return out


def _generate_verified(make, evidence: list[EvidenceItem], claims_key="claims"):
    """Call the generator, verify, regenerate once with feedback if claims failed."""
    raw = make("")
    if output_leaks(json.dumps(raw)):
        raise LLMBadOutput("output failed the canary check")
    kept, failed = verify_claims(raw.get(claims_key) or [], evidence)
    regenerated = False
    if failed:
        raw2 = make(feedback_for(failed))
        if not output_leaks(json.dumps(raw2)):
            kept2, failed2 = verify_claims(raw2.get(claims_key) or [], evidence)
            if len(kept2) >= len(kept):
                raw, kept, failed, regenerated = raw2, kept2, failed2, True
    return raw, kept, failed, regenerated


# ---------------------------------------------------------------- ask (all routes)
def ask(question: str, paper_filter: Optional[list[str]] = None) -> AskResponse:
    t0 = time.time()
    titles = _titles()
    warnings = []
    if is_suspicious(question):
        warnings.append("Your question contains instruction-like text. It was treated only as a question.")
    if not titles:
        return _finish(AskResponse(question=question, route="lookup", status="insufficient_evidence",
                                   missing_info="No papers are indexed yet.", warnings=warnings), t0)

    dec = route(question, paper_filter)
    base = AskResponse(question=question, route=dec.route, status="answered", warnings=warnings)

    if dec.route == "not_in_collection":
        base.status = "not_in_collection"
        base.missing_info = f"“{dec.unknown_name}” is not one of the papers in this collection."
        base.options = [f"{pid} · {_short(t)}" for pid, t in titles.items()]
        return _finish(base, t0)

    if dec.route == "clarify":
        base.status = "needs_clarification"
        names = {_short(t).lower(): t for t in titles.values()}
        if dec.paper_ids:
            first = _short(titles.get(dec.paper_ids[0], ""))
            base.options = [f"Compare {first} and {_short(t)}" for pid, t in titles.items()
                            if pid != dec.paper_ids[0]][:4]
        else:
            base.options = [f"Compare {a} and {b}" for a, b in SUGGESTED_PAIRS
                            if any(a.lower() in n for n in names) and any(b.lower() in n for n in names)]
        base.missing_info = "Which papers should I compare? Pick a pair or name two papers."
        return _finish(base, t0)

    try:
        if dec.route == "visual":
            resp = _visual(question, dec, titles, base)
            if resp is not None:
                return _finish(resp, t0)
            dec.route = base.route = "lookup"
        if dec.route == "compare":
            if dec.collection_wide or dec.focused or len(dec.paper_ids) < 2:
                return _finish(_lookup(question, dec, titles, base, per_paper=True), t0)
            return _finish(_compare(dec.paper_ids, list(ASPECTS), titles, base, dec.with_figures), t0)
        if dec.route == "synthesis":
            return _finish(_synthesis(question, dec.paper_ids or list(titles), titles, base), t0)
        return _finish(_lookup(question, dec, titles, base, per_paper=len(dec.paper_ids) >= 2), t0)
    except (LLMUnavailable, LLMBadOutput) as exc:
        log.warning("Generation unavailable: %s", exc)
        base.status = "generation_unavailable"
        base.sections = []
        base.warnings.append("The language model is unavailable right now, so here is the retrieved evidence only.")
        return _finish(base, t0)


def _lookup(question: str, dec: RouteDecision, titles, resp: AskResponse, per_paper: bool) -> AskResponse:
    if per_paper:
        pids = dec.paper_ids or list(titles)
        results, info = [], {"best_dense": 0.0, "reranked": False, "expanded": False}
        for pid in pids:
            r, i = search.search(question, [pid], k=3 if len(pids) <= 4 else 2)
            results += r
            info = {"best_dense": max(info["best_dense"], i["best_dense"]),
                    "reranked": info["reranked"] or i["reranked"], "expanded": info["expanded"] or i["expanded"]}
    else:
        results, info = search.search(question, dec.paper_ids or None)
    evidence = gen.build_evidence(_dedupe(results), titles)
    resp.evidence = evidence
    resp.checks = Checks(best_score=round(info["best_dense"], 3), expanded=info["expanded"],
                         reranked=info["reranked"])

    # Check 1: weak evidence after expansion -> refuse without calling the LLM.
    if not evidence or info["best_dense"] < config.MIN_EVIDENCE_SCORE:
        resp.status = "insufficient_evidence"
        resp.missing_info = "The papers do not contain passages that match this question closely enough."
        return resp

    raw, kept, failed, regen = _generate_verified(lambda fb: gen.answer_lookup(question, evidence, fb), evidence)
    return _close_answer(resp, raw, kept, failed, regen, "Answer")


def _close_answer(resp, raw, kept, failed, regen, title) -> AskResponse:
    total = len(kept) + len(failed)
    resp.checks.claims_total, resp.checks.claims_dropped, resp.checks.regenerated = total, len(failed), regen
    # Check 2: the model says the evidence is insufficient.
    if not raw.get("sufficient", True) and not kept:
        resp.status = "insufficient_evidence"
        resp.missing_info = str(raw.get("missing_info") or "The retrieved passages do not answer this question.")
        return resp
    # Check 3: most claims failed verification.
    if total == 0 or len(kept) * 2 < total:
        resp.status = "insufficient_evidence"
        resp.missing_info = "The answer could not be verified against the papers, so it was withheld."
        return resp
    resp.sections = [AnswerSection(title=title, claims=kept)]
    resp.missing_info = str(raw.get("missing_info") or "")
    if failed:
        resp.warnings.append(f"{len(failed)} unsupported claim(s) were removed by the citation check.")
    return resp


def _visual(question: str, dec: RouteDecision, titles, resp: AskResponse) -> Optional[AskResponse]:
    fig = None
    if dec.figure_number is not None:
        candidates = dec.paper_ids or list(titles)
        matches = [f for pid in candidates if (f := db.find_figure(pid, dec.figure_kind, dec.figure_number))]
        if len(matches) == 1:
            fig = matches[0]
        elif len(matches) > 1:
            resp.route, resp.status = "clarify", "needs_clarification"
            resp.missing_info = f"Several papers have {dec.figure_kind} {dec.figure_number}. Which paper?"
            resp.options = [f"Explain {dec.figure_kind.title()} {dec.figure_number} of {_short(titles[m.paper_id])}"
                            for m in matches[:6]]
            return resp
    if fig is None:
        results, _ = search.search(question, dec.paper_ids or None, types=["figure", "table"], k=1)
        if results and results[0].chunk.figure_id:
            fig = db.get_figure(results[0].chunk.figure_id)
    if fig is None:
        return None

    store_chunks = search.get_store().chunks
    card = store_chunks.get(f"{fig.figure_id}-card")
    scored = [ScoredChunk(chunk=card, score=1.0, dense=1.0)] if card else []
    scored += [ScoredChunk(chunk=c, score=0.5) for c in db.get_chunks(fig.linked_chunk_ids)]
    evidence = gen.build_evidence(scored, titles)
    resp.evidence, resp.figure_ids = evidence, [fig.figure_id]
    image = (config.FIGURES_DIR / fig.image_path).read_bytes()
    raw, kept, failed, regen = _generate_verified(
        lambda fb: gen.answer_visual(question, fig, evidence, image, fb), evidence)
    label = f"{fig.kind.title()} {fig.number} · {_short(titles.get(fig.paper_id, ''))} · page {fig.page}"
    if raw.get("legible") is False or not fig.legible:
        resp.warnings.append("The figure could not be read clearly; only what is legible or stated in the text "
                             "is reported.")
    if fig.crop_mode == "full_page":
        resp.warnings.append("The figure could not be cropped, so the whole page was analysed.")
    return _close_answer(resp, raw, kept, failed, regen, label)


def _compare(paper_ids: list[str], aspects: list[str], titles, resp: AskResponse,
             with_figures: bool = False) -> AskResponse:
    missing = [p for p in paper_ids if p not in titles]
    paper_ids = [p for p in paper_ids if p in titles][:4]
    if len(paper_ids) < 2:
        resp.status = "insufficient_evidence"
        resp.missing_info = ("These papers are not indexed yet: " + ", ".join(missing)) if missing else \
            "Two indexed papers are needed for a comparison."
        return resp
    queries, filters = [], []
    for pid in paper_ids:
        for a in aspects:
            queries.append(f"{_short(titles[pid])} {ASPECTS.get(a, a)}")
            filters.append(pid)
    vectors = embedder.embed(queries, task="RETRIEVAL_QUERY")
    results: list[ScoredChunk] = []
    for q, vec, pid in zip(queries, vectors, filters):
        r, _ = search.hybrid([q], [pid], k=2, vectors=[vec])
        results += r
    if with_figures:
        for pid in paper_ids:
            r, _ = search.hybrid([f"{_short(titles[pid])} architecture overview diagram"], [pid],
                                 types=["figure"], k=1)
            results += r
    evidence = gen.build_evidence(_dedupe(results), titles)
    resp.evidence = evidence
    resp.figure_ids = [e.figure_id for e in evidence if e.figure_id]
    papers = [{"paper_id": pid, "title": titles[pid], "short": _short(titles[pid])} for pid in paper_ids]

    def make(fb: str):
        return gen.answer_compare(papers, aspects, evidence, "", fb)

    raw = make("")
    if output_leaks(json.dumps(raw)):
        raise LLMBadOutput("output failed the canary check")
    # Collect every cell and summary claim, verify them all in one pass.
    batch, slots = [], []
    for r_i, row in enumerate(raw.get("rows") or []):
        for cell in row.get("cells") or []:
            if cell.get("evidence_id"):
                batch.append({**cell, "kind": "from_paper"})
                slots.append(("cell", r_i, str(cell.get("paper_id", ""))))
    section_keys = (("similarities", "Similarities"), ("differences", "Differences"),
                    ("trade_offs", "Trade-offs"), ("limitations", "Limitations"))
    for key, _ in section_keys:
        for item in raw.get(key) or []:
            if isinstance(item, dict):
                batch.append(item)
                slots.append(("section", key, ""))
    results = verify_aligned(batch, evidence)
    verified_cells = {(s[1], s[2]): res for s, res in zip(slots, results) if s[0] == "cell"}

    rows = []
    for r_i, row in enumerate(raw.get("rows") or []):
        cells = []
        for cell in row.get("cells") or []:
            pid = str(cell.get("paper_id", ""))
            if not cell.get("evidence_id"):
                cells.append(CompareCell(paper_id=pid, claim=Claim(
                    text="Not reported in the retrieved evidence", note="not_reported")))
                continue
            claim, _ = verified_cells.get((r_i, pid), (None, ""))
            cells.append(CompareCell(paper_id=pid, claim=claim or Claim(
                text="Not verified against the papers", note="unverified")))
        rows.append(CompareRow(aspect=str(row.get("aspect", "")), cells=cells))
    resp.table = CompareTable(papers=papers, rows=rows)
    for key, title in section_keys:
        kept = [res[0] for s, res in zip(slots, results) if s[0] == "section" and s[1] == key and res[0]]
        if kept:
            resp.sections.append(AnswerSection(title=title, claims=kept))
    total, dropped = len(results), sum(1 for c, _ in results if c is None)
    note = str(raw.get("comparability_note") or "")
    if note:
        resp.warnings.append(f"Comparability: {note}")
    resp.checks = Checks(claims_total=total, claims_dropped=dropped, reranked=search._ranker is not None)
    if dropped:
        resp.warnings.append(f"{dropped} unsupported statement(s) were removed by the citation check.")
    return resp


def _synthesis(focus: str, paper_ids: list[str], titles, resp: AskResponse) -> AskResponse:
    paper_ids = [p for p in paper_ids if p in titles]
    if not paper_ids:
        resp.status = "insufficient_evidence"
        resp.missing_info = "None of the requested papers are indexed yet."
        return resp
    queries, filters = [], []
    for pid in paper_ids:
        for q in ("main contribution and method", "limitations and future work"):
            queries.append(f"{_short(titles[pid])} {q}")
            filters.append(pid)
    if focus:
        queries.append(focus)
        filters.append(None)
    vectors = embedder.embed(queries, task="RETRIEVAL_QUERY")
    results: list[ScoredChunk] = []
    for q, vec, pid in zip(queries, vectors, filters):
        r, _ = search.hybrid([q], [pid] if pid else paper_ids, k=1 if pid else 4, vectors=[vec])
        results += r
    evidence = gen.build_evidence(_dedupe(results), titles)
    resp.evidence = evidence
    cards = db.get_cards(paper_ids)
    cards_text = "\n".join(
        f"{pid} {_short(titles[pid])}: objective={((c.get('objective') or {}).get('text', ''))}; "
        f"method={((c.get('method') or {}).get('text', ''))}; "
        f"limitations={', '.join((c.get('limitations') or {}).get('items', []))}; "
        f"benchmarks={', '.join((c.get('benchmarks') or {}).get('items', []))}"
        for pid, c in cards.items())

    raw = gen.answer_synthesis(focus, cards_text, evidence, "")
    if output_leaks(json.dumps(raw)):
        raise LLMBadOutput("output failed the canary check")
    groups = (("themes", "Themes and approaches", None),
              ("recurring_limitations", "Recurring limitations", None),
              ("inconsistencies", "Inconsistent or conflicting claims", None),
              ("gaps", "Research gaps (AI-generated suggestions)", "ai_suggestion"))
    batch, tags = [], []
    for key, _, kind in groups:
        for item in raw.get(key) or []:
            if isinstance(item, dict):
                batch.append({**item, "kind": kind} if kind else item)
                tags.append(key)
    results = verify_aligned(batch, evidence)
    for key, title, _ in groups:
        kept = [c for t, (c, _r) in zip(tags, results) if t == key and c]
        if kept:
            resp.sections.append(AnswerSection(title=title, claims=kept))
    total, dropped = len(results), sum(1 for c, _ in results if c is None)
    resp.checks = Checks(claims_total=total, claims_dropped=dropped)
    if not resp.sections:
        resp.status = "insufficient_evidence"
        resp.missing_info = str(raw.get("missing_info") or "No synthesis could be verified against the papers.")
    elif dropped:
        resp.warnings.append(f"{dropped} unsupported statement(s) were removed by the citation check.")
    return resp


# ---------------------------------------------------------------- direct endpoints
def compare(paper_ids: list[str], aspects: Optional[list[str]] = None) -> AskResponse:
    t0 = time.time()
    titles = _titles()
    q = "Compare " + " and ".join(_short(titles.get(p, p)) for p in paper_ids)
    resp = AskResponse(question=q, route="compare", status="answered")
    try:
        return _finish(_compare(paper_ids, aspects or list(ASPECTS), titles, resp), t0)
    except (LLMUnavailable, LLMBadOutput):
        resp.status = "generation_unavailable"
        resp.warnings.append("The language model is unavailable right now, so here is the retrieved evidence only.")
        return _finish(resp, t0)


def synthesis(focus: Optional[str], paper_ids: Optional[list[str]] = None) -> AskResponse:
    t0 = time.time()
    titles = _titles()
    resp = AskResponse(question=focus or "Literature synthesis of the collection", route="synthesis",
                       status="answered")
    if focus and is_suspicious(focus):
        resp.warnings.append("Your focus text contains instruction-like text. It was treated only as a question.")
    try:
        return _finish(_synthesis(focus or "", paper_ids or list(titles), titles, resp), t0)
    except (LLMUnavailable, LLMBadOutput):
        resp.status = "generation_unavailable"
        resp.warnings.append("The language model is unavailable right now, so here is the retrieved evidence only.")
        return _finish(resp, t0)
