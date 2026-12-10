"""Figure and table extraction: caption-anchored crops, crop validation, full-page fallback, overrides."""
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .. import config

log = logging.getLogger("researchiq.figures")

CAPTION = re.compile(r"^\s*(Figure|Fig\.|Table)\s*(\d+)\s*[:.|]\s*(.+)", re.I | re.S)


@dataclass
class ExtractedVisual:
    kind: str            # figure | table
    number: int
    page: int            # 1-based
    caption: str
    image_path: str
    crop_mode: str       # crop | full_page | override
    table_markdown: str = ""


def _load_overrides() -> dict:
    if config.OVERRIDES_PATH.exists():
        try:
            return json.loads(config.OVERRIDES_PATH.read_text())
        except Exception:
            log.warning("figure_overrides.json is not valid JSON; ignoring it")
    return {}


def _graphic_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    rects = []
    for info in page.get_image_info():
        rects.append(pymupdf.Rect(info["bbox"]))
    try:
        for d in page.get_drawings():
            r = pymupdf.Rect(d["rect"])
            if r.width > 2 or r.height > 2:
                rects.append(r)
    except Exception:
        pass
    return rects


def _column_span(page: pymupdf.Page, cap: pymupdf.Rect) -> tuple[float, float]:
    """Captions in one column of a two-column page crop that column; wide captions crop the full width."""
    w = page.rect.width
    if cap.width > w * 0.5:
        return 0, w
    if cap.x1 <= w * 0.55:
        return 0, w * 0.52
    if cap.x0 >= w * 0.45:
        return w * 0.48, w
    return 0, w


def _figure_region(page: pymupdf.Page, cap: pymupdf.Rect, graphics: list[pymupdf.Rect]):
    x0, x1 = _column_span(page, cap)
    limit = cap.y0 - page.rect.height * 0.75
    picked = [r for r in graphics
              if r.y1 <= cap.y0 + 4 and r.y0 >= limit and r.x1 > x0 and r.x0 < x1]
    if not picked:
        return None
    region = pymupdf.Rect(picked[0])
    for r in picked[1:]:
        region |= r
    region |= cap
    return region & page.rect


def _table_region(page: pymupdf.Page, cap: pymupdf.Rect, tables):
    below = [t for t in tables if t.bbox[1] >= cap.y0 - 4 and t.bbox[1] - cap.y1 < page.rect.height * 0.5]
    above = [t for t in tables if t.bbox[3] <= cap.y0 + 4]       # some papers caption tables below
    best = min(below, key=lambda t: t.bbox[1] - cap.y1) if below else (
        max(above, key=lambda t: t.bbox[3]) if above else None)
    if best is None:
        return None, ""
    region = pymupdf.Rect(best.bbox) | cap
    try:
        md = best.to_markdown()
    except Exception:
        md = ""
    return region & page.rect, md


def _crop_ok(pix: pymupdf.Pixmap) -> bool:
    """Reject crops that are tiny or almost blank."""
    if pix.width < 120 or pix.height < 60:
        return False
    samples = pix.samples
    step = max(1, len(samples) // 20000)
    values = samples[::step]
    if not values:
        return False
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return var > 60  # near-uniform images are blank


def _save(page: pymupdf.Page, clip, path: Path) -> bool:
    pix = page.get_pixmap(dpi=150, clip=clip)
    if clip is not None and not _crop_ok(pix):
        return False
    pix.save(str(path))
    return True


def extract_visuals(pdf_path: str, paper_id: str) -> list[ExtractedVisual]:
    overrides = _load_overrides()
    out: list[ExtractedVisual] = []
    seen: set[tuple[str, int]] = set()
    doc = pymupdf.open(pdf_path)
    for pno, page in enumerate(doc):
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        captions = []
        for b in blocks:
            text = " ".join(b[4].split())
            m = CAPTION.match(text)
            if m and len(text) > 12:
                kind = "table" if m.group(1).lower().startswith("tab") else "figure"
                captions.append((kind, int(m.group(2)), text, pymupdf.Rect(b[:4])))
        if not captions:
            continue
        graphics = _graphic_rects(page)
        try:
            tables = page.find_tables().tables
        except Exception:
            tables = []

        for kind, number, caption, cap in captions:
            if (kind, number) in seen:
                continue
            seen.add((kind, number))
            fig_id = f"{paper_id}-{'T' if kind == 'table' else 'F'}{number}"
            path = config.FIGURES_DIR / f"{fig_id}.png"
            table_md = ""
            mode = "crop"
            ov = overrides.get(fig_id)
            target_page = page
            if ov:
                target_page = doc[int(ov.get("page", pno + 1)) - 1]
                clip = None if ov.get("full_page") else pymupdf.Rect(ov["bbox"])
                _save(target_page, clip, path)
                mode = "override"
            else:
                if kind == "figure":
                    clip = _figure_region(page, cap, graphics)
                else:
                    clip, table_md = _table_region(page, cap, tables)
                if clip is None or not _save(page, clip, path):
                    _save(page, None, path)
                    mode = "full_page"
            out.append(ExtractedVisual(kind=kind, number=number, page=target_page.number + 1,
                                       caption=caption[:600], image_path=path.name, crop_mode=mode,
                                       table_markdown=table_md[:4000]))
    doc.close()
    return out
