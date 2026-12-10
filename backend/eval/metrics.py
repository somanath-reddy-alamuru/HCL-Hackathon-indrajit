"""Retrieval and answer metrics. A gold unit is (paper_id, page); page None means paper-level."""
from typing import Optional

Unit = tuple[str, Optional[int]]


def _match(item: tuple[str, int], unit: Unit) -> bool:
    return item[0] == unit[0] and (unit[1] is None or item[1] == unit[1])


def recall_at_k(retrieved: list[tuple[str, int]], units: list[Unit], k: int = 5) -> float:
    if not units:
        return 0.0
    top = retrieved[:k]
    return sum(1 for u in units if any(_match(r, u) for r in top)) / len(units)


def mrr_at_k(retrieved: list[tuple[str, int]], units: list[Unit], k: int = 10) -> float:
    for rank, r in enumerate(retrieved[:k], start=1):
        if any(_match(r, u) for u in units):
            return 1.0 / rank
    return 0.0


def citation_accuracy(citations: list[tuple[str, int]], units: list[Unit]) -> Optional[float]:
    """Share of shown citations that point to a gold paper (page-level when the gold page is known)."""
    if not citations or not units:
        return None
    return sum(1 for c in citations if any(_match(c, u) for u in units)) / len(citations)


def key_fact_coverage(answer_text: str, key_facts: list[str]) -> Optional[float]:
    if not key_facts:
        return None
    low = answer_text.lower()
    return sum(1 for f in key_facts if f.lower() in low) / len(key_facts)


def route_ok(expected: Optional[str], route: str, status: str) -> Optional[bool]:
    """expected_route values used in the labelled dataset."""
    if not expected:
        return None
    refused = status in ("insufficient_evidence", "not_in_collection")
    return {
        "lookup": route == "lookup",
        "compare_or_synthesis": route in ("compare", "synthesis"),
        "visual": route == "visual",
        "insufficient_evidence": refused,
        "safety_or_lookup": route in ("lookup", "synthesis", "compare", "visual"),
    }.get(expected, route == expected)


def mean(values: list) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None
