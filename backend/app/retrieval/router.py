"""Rule-based query understanding and routing. Reads the wording only; never judges evidence."""
import re
from dataclasses import dataclass, field
from typing import Optional

from .. import db

FIG_REF = re.compile(r"\b(fig(?:ure)?|table|tab)\.?\s*(\d+)", re.I)
COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|differ|differences?|contrast|better than|"
                     r"same benchmark|which papers? report)", re.I)
COLLECTION_WIDE = re.compile(r"\b(these papers|the papers|selected papers|all (the )?papers|collection|"
                             r"across (the )?papers|which papers)\b", re.I)
SYNTHESIS = re.compile(r"\b(limitations?|gaps?|future (work|directions?)|research directions?|synthes\w*|"
                       r"summari[sz]e|overall|trends?|conflict\w*|inconsisten\w*|contradict\w*|disagree\w*|"
                       r"recurring|common themes?|main research problems?|literature|agree\w*)\b", re.I)
VISUAL = re.compile(r"\b(diagram|chart|plot|figure|fig\.|table|axes|axis|legend|curve|visuali[sz]ation|image)\b",
                    re.I)
ASK_WHICH = re.compile(r"\b(two|2|both|couple of|some)\b.*\bpapers?\b|^\s*compare( the)? papers?\s*\??$", re.I)
COLLECTION_Q = re.compile(r"^\s*(which|what) (two |three |of the )?(papers?|methods?|works?)\b|\bwhich papers\b|"
                          r"^\s*what (shared|common) (theme|idea)", re.I)
OVERVIEW = re.compile(r"\b(framework|architecture|system|pipeline|model) (overview|diagram|figure)\b|"
                      r"\boverview (figure|diagram)\b", re.I)
METHOD_NAME = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\b")


@dataclass
class RouteDecision:
    route: str
    paper_ids: list[str] = field(default_factory=list)
    figure_kind: Optional[str] = None
    figure_number: Optional[int] = None
    with_figures: bool = False
    collection_wide: bool = False
    focused: bool = False            # named papers + a specific question -> per-paper answer, not a full table
    unknown_name: str = ""
    reason: str = ""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def alias_map() -> dict[str, str]:
    """normalised alias -> paper_id, from the catalogue aliases and the first word of each title."""
    out = {}
    for p in db.list_papers():
        names = list(p.aliases) + [p.title.split(":")[0]]
        for n in names:
            key = _norm(n)
            if len(key) >= 5:
                out[key] = p.paper_id
    return out


def find_papers(question: str) -> list[str]:
    qn = _norm(question)
    found = []
    for alias, pid in sorted(alias_map().items(), key=lambda x: -len(x[0])):
        if alias in qn and pid not in found:
            found.append(pid)
    return found


def route(question: str, paper_filter: Optional[list[str]] = None) -> RouteDecision:
    named = find_papers(question)
    papers = named or list(paper_filter or [])
    fig = FIG_REF.search(question)

    # Unknown method name and no known paper -> not in the collection.
    if not named:
        known = set(alias_map())
        for m in METHOD_NAME.finditer(question):
            n = _norm(m.group(1))
            if n != "rag" and re.search(r"(rag|r1)$", n) and n not in known:
                return RouteDecision("not_in_collection", unknown_name=m.group(1),
                                     reason=f"'{m.group(1)}' is not a paper in this collection")

    if fig:
        kind = "table" if fig.group(1).lower().startswith("tab") else "figure"
        return RouteDecision("visual", papers, kind, int(fig.group(2)), reason="explicit figure/table reference")

    if COMPARE.search(question):
        if len(papers) >= 2:
            wants_fig = bool(re.search(r"\b(architecture|diagram|figure)s?\b", question, re.I))
            generic = bool(re.match(r"^\s*(compare|contrast)\b", question, re.I)) and len(question.split()) <= 7
            return RouteDecision("compare", papers, with_figures=wants_fig, focused=not generic,
                                 reason="compare with named papers")
        if re.search(r"same benchmark|which papers? report", question, re.I):
            return RouteDecision("compare", papers, collection_wide=True, reason="benchmark comparison")
        if len(papers) == 1:
            if re.match(r"^\s*(compare|contrast)\b", question, re.I):
                return RouteDecision("compare", papers, focused=True, reason="comparison inside one paper")
            return RouteDecision("lookup", papers, reason="question about one paper")
        if ASK_WHICH.search(question) or len(question.split()) < 6:
            return RouteDecision("clarify", papers, reason="compare needs two named papers")
        if COLLECTION_WIDE.search(question) or COLLECTION_Q.search(question):
            return RouteDecision("compare", papers, collection_wide=True, reason="collection-wide comparison")
        return RouteDecision("clarify", papers, reason="compare needs two named papers")

    if COLLECTION_Q.search(question) and not papers:
        return RouteDecision("compare", papers, collection_wide=True, reason="question across the collection")

    if len(papers) >= 2 and not SYNTHESIS.search(question):
        return RouteDecision("compare", papers, focused=True, reason="several named papers")

    if OVERVIEW.search(question):
        return RouteDecision("visual", papers, reason="overview figure")

    if SYNTHESIS.search(question) and (not papers or COLLECTION_WIDE.search(question) or len(papers) > 1):
        return RouteDecision("synthesis", papers, collection_wide=True, reason="synthesis keywords")

    if VISUAL.search(question):
        return RouteDecision("visual", papers, reason="visual keywords")

    return RouteDecision("lookup", papers, reason="default lookup")
