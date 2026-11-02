"""PDF bookmarks (the embedded outline) as the section structure. No Docker needed.

Each bookmark becomes a heading at its outline level. Body text is every text
block from the bookmark's position up to the next bookmark's position.
"""
from typing import List, Optional, Tuple

import fitz

from .._text import clean_space


def read_outline(pdf_path: str) -> List[list]:
    """The PDF's outline exactly as PyMuPDF reports it: [[level, title, page], ...]."""
    with fitz.open(pdf_path) as doc:
        return doc.get_toc(simple=True)


def has_outline(pdf_path: str) -> bool:
    try:
        return len(read_outline(pdf_path)) > 0
    except Exception:
        return False


def _bookmark_positions(doc: fitz.Document, toc: List[list]) -> List[Tuple[int, int, str, int, float]]:
    """[(level, page_index, title, order, y)] with a y position for every bookmark."""
    out = []
    for order, entry in enumerate(toc):
        level, title, page = entry[0], entry[1], entry[2]
        dest = entry[3] if len(entry) > 3 and isinstance(entry[3], dict) else {}
        pno = page - 1
        if pno < 0 or pno >= doc.page_count:
            continue  # bookmark points nowhere (external link or broken)
        y: Optional[float] = None
        to = dest.get("to")
        if to is not None and dest.get("kind") == fitz.LINK_GOTO:
            # PyMuPDF reports `to` in page coordinates (origin top-left).
            if 0 <= to.y <= doc[pno].rect.height:
                y = to.y
        if y is None:
            hits = doc[pno].search_for(title.strip()[:80]) if title.strip() else []
            y = hits[0].y0 if hits else 0.0
        out.append((level, pno, title, order, y))
    return out


def _strip_heading(text: str, title: str) -> str:
    """Drop the bookmark title when the section body starts with it."""
    t = clean_space(title)
    if not t:
        return text
    for i in range(len(t), min(len(text), 3 * len(t)) + 1):
        if clean_space(text[:i]) == t:
            return text[i:].lstrip()
    return text


def extract_sections(pdf_path: str) -> Tuple[List[Tuple[int, str, str]], str]:
    """Return ([(level, heading, text)], preamble)."""
    with fitz.open(pdf_path) as doc:
        toc = doc.get_toc(simple=False)
        if not toc:
            raise ValueError(f"{pdf_path} has no bookmarks (outline)")
        marks = _bookmark_positions(doc, toc)
        if not marks:
            raise ValueError(f"{pdf_path} has no usable bookmarks")
        # Sections are defined by position in the document, so order bookmarks by position.
        marks.sort(key=lambda m: (m[1], m[4], m[3]))

        blocks = []  # (page, y0, text)
        for pno in range(doc.page_count):
            for b in doc[pno].get_text("blocks", sort=True):
                if b[6] != 0:  # image block
                    continue
                txt = b[4].strip()
                if txt:
                    blocks.append((pno, b[1], txt))

    tol = 2.0  # points; a heading block starts at (about) the bookmark's y
    bodies = [[] for _ in marks]
    preamble = []
    mi = -1
    for pno, y0, txt in blocks:
        while mi + 1 < len(marks) and (marks[mi + 1][1], marks[mi + 1][4] - tol) <= (pno, y0):
            mi += 1
        (preamble if mi < 0 else bodies[mi]).append(txt)

    sections = []
    for (level, _, title, _, _), body in zip(marks, bodies):
        text = "\n\n".join(body)
        text = _strip_heading(text, title)
        sections.append((level, title, text))
    return sections, "\n\n".join(preamble)
