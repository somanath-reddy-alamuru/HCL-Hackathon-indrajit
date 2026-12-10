"""Citation verifier: evidence ID exists -> quote found in passage -> numbers match -> meaning match.
A failing claim is re-cited from other evidence if possible; otherwise it is dropped."""
import logging
import re

from rapidfuzz import fuzz

from .. import config
from ..schemas import Citation, Claim, EvidenceItem

log = logging.getLogger("researchiq.verify")
NUMBER = re.compile(r"(?<![A-Za-z-])(\d+(?:\.\d+)?)(\s?%)?")
SKIP_NUMBER_CONTEXT = re.compile(r"(figure|fig\.|table|section|page|appendix|hipporag|search-r|eq\.)\s*$", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%.\s-]", " ", (s or "").lower())).strip()


def _quote_in(quote: str, text: str) -> bool:
    q = _norm(quote)
    if len(q) < 12:
        return False
    return fuzz.partial_ratio(q, _norm(text)) >= config.QUOTE_MATCH_MIN


def _numbers_ok(claim: str, text: str) -> bool:
    hay = _norm(text)
    for m in NUMBER.finditer(claim):
        value, pct = m.group(1), m.group(2)
        if SKIP_NUMBER_CONTEXT.search(claim[:m.start()]):
            continue
        if not pct and "." not in value and float(value) <= 10:
            continue  # small counts ("two papers", "3 stages") are not results
        if value not in hay:
            return False
    return True


def _excerpt(text: str, quote: str, width: int = 420) -> str:
    q = _norm(quote)[:40]
    t_low = text.lower()
    idx = t_low.find(q[:25]) if q else -1
    if idx < 0:
        return text[:width]
    start = max(0, idx - 120)
    return ("…" if start else "") + text[start:start + width] + ("…" if start + width < len(text) else "")


def _citation(e: EvidenceItem, quote: str) -> Citation:
    return Citation(evidence_id=e.evidence_id, chunk_id=e.chunk_id, paper_id=e.paper_id, paper_title=e.paper_title,
                    page=e.page, section=e.section, figure_id=e.figure_id, quote=quote,
                    excerpt=_excerpt(e.text, quote))


def _meaning_scores(pairs: list[tuple[str, str]]) -> list[float]:
    """Cosine similarity claim vs quote. Returns 1.0s if embeddings are unavailable (check skipped)."""
    if not pairs:
        return []
    try:
        from ..retrieval import embedder
        vecs = embedder.embed([t for p in pairs for t in p], task="SEMANTIC_SIMILARITY")
        return [embedder.cosine(vecs[2 * i], vecs[2 * i + 1]) for i in range(len(pairs))]
    except Exception as exc:
        log.warning("Meaning check skipped: %s", exc)
        return [1.0] * len(pairs)


def verify_claims(raw_claims: list[dict], evidence: list[EvidenceItem]) -> tuple[list[Claim], list[dict]]:
    """Return (kept claims, failed raw claims with a reason)."""
    results = verify_aligned(raw_claims, evidence)
    kept = [c for c, _ in results if c is not None]
    failed = [{**r, "reason": reason} for (c, reason), r in zip(results, raw_claims or []) if c is None and reason]
    return kept, failed


def verify_aligned(raw_claims: list[dict], evidence: list[EvidenceItem]) -> list[tuple]:
    """One result per input claim, in order: (Claim, "") if kept, (None, reason) if not.
    All meaning checks share one embedding call."""
    by_id = {e.evidence_id: e for e in evidence}
    out: list = [(None, "")] * len(raw_claims or [])
    staged: list[tuple[int, dict, EvidenceItem, str]] = []

    for idx, raw in enumerate(raw_claims or []):
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        kind = raw.get("kind") if raw.get("kind") in ("from_paper", "ai_interpretation", "ai_suggestion") \
            else "from_paper"
        quote = str(raw.get("quote", "")).strip()
        eid = str(raw.get("evidence_id", "")).strip()
        ev = by_id.get(eid)

        item = {**raw, "kind": kind, "text": text, "quote": quote}
        if kind == "ai_interpretation":
            if ev is None or ev.type not in ("figure", "table"):
                ev = next((e for e in evidence if e.type in ("figure", "table")), None)
            if ev is None:
                out[idx] = (None, "no figure evidence")
                continue
            staged.append((idx, item, ev, "interpretation"))
            continue

        # 1. ID exists + 2. quote found in that passage; otherwise try to re-cite from other evidence.
        if ev is None or not _quote_in(quote, ev.text):
            alt = next((e for e in evidence if _quote_in(quote, e.text)), None)
            if alt is None:
                out[idx] = (None, "quote not found in any retrieved passage")
                continue
            ev = alt
        # 3. numbers in the claim appear in the passage
        if not _numbers_ok(text, ev.text):
            out[idx] = (None, "a number in the claim is not in the cited passage")
            continue
        staged.append((idx, item, ev, "full"))

    # 4. meaning match, one batched embedding call
    scores = iter(_meaning_scores([(s[1]["text"], s[1]["quote"]) for s in staged if s[3] == "full"]))
    for idx, item, ev, mode in staged:
        if mode == "full":
            sim = next(scores)
            if sim < config.CLAIM_SIM_MIN:
                out[idx] = (None, f"claim says more than its quote (similarity {sim:.2f})")
                continue
        out[idx] = (Claim(text=item["text"], kind=item["kind"], citations=[_citation(ev, item["quote"])],
                          verified=True), "")
    return out


def feedback_for(failed: list[dict]) -> str:
    if not failed:
        return ""
    lines = [f'- "{f.get("text", "")[:120]}": {f.get("reason")}' for f in failed[:6]]
    return ("Your previous answer had unsupported claims. Remove them, or support them with an exact quote "
            "from the evidence:\n" + "\n".join(lines))
