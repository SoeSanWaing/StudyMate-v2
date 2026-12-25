"""PDF preview + citation viewer rendering (PRD S3, C3).

Renders a PDF page to a PNG image so the UI can show page thumbnails, a page
viewer, and clickable-citation views that open at a page with the cited extract
highlighted. Page images mean clickable citations don't depend on a browser PDF
viewer (PRD 6.4 note).

Page-number convention: CITATIONS are 1-based (what a human sees); PyMuPDF is
0-based, so ``render_page`` renders ``page_number - 1``. Every call site passes a
1-based int.

Uses PyMuPDF via ``import pymupdf`` (the modern name; ``fitz`` is deprecated).
Everything degrades gracefully: if PyMuPDF isn't installed the render functions
return ``None``/``[]`` and callers show a plain "preview unavailable" message.
"""

from __future__ import annotations

import logging
from typing import List, Optional

logger = logging.getLogger("studymate")


def available() -> bool:
    """True if PyMuPDF is importable (page rendering possible)."""
    try:
        import pymupdf  # noqa: F401
        return True
    except Exception:
        return False


def page_count(pdf_bytes: bytes) -> int:
    """Number of pages, or 0 if it can't be read."""
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return doc.page_count
    except Exception as e:
        logger.debug("page_count failed: %s", e)
        return 0


def render_page(pdf_bytes: bytes, page_number: int, *, zoom: float = 2.0,
                highlight: Optional[str] = None,
                source_id: str = "") -> Optional[bytes]:
    """Render a 1-based ``page_number`` to PNG bytes (highlighting optional).

    Converts to PyMuPDF's 0-based index (``page_number - 1``). ``page_number``
    MUST be an int (store.py normalises floats away). Returns None on any error,
    logging the exception type + message with the source id and page only.
    """
    try:
        import pymupdf

        pno = int(page_number)
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            idx = max(0, min(doc.page_count - 1, pno - 1))  # 1-based -> 0-based
            page = doc[idx]
            if highlight:
                for quads in _highlight_spans(page, highlight):
                    page.add_highlight_annot(quads)
            matrix = pymupdf.Matrix(zoom, zoom)
            return page.get_pixmap(matrix=matrix).tobytes("png")
    except Exception as e:
        logger.warning("render_page failed (source_id=%s page=%s): %s: %s",
                       source_id or "?", page_number,
                       type(e).__name__, str(e)[:200])
        return None


def thumbnails(pdf_bytes: bytes, *, max_pages: int = 12,
               zoom: float = 0.5) -> List[bytes]:
    """Render up to ``max_pages`` small page images (for the preview grid)."""
    out: List[bytes] = []
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            matrix = pymupdf.Matrix(zoom, zoom)
            for i in range(min(doc.page_count, max_pages)):
                try:
                    out.append(doc[i].get_pixmap(matrix=matrix).tobytes("png"))
                except Exception:
                    continue
    except Exception as e:
        logger.debug("thumbnails failed: %s", e)
    return out


def _highlight_spans(page, snippet: str):
    """Yield highlight quads for the best matches of ``snippet`` on a page."""
    candidates = []
    s = " ".join((snippet or "").split())
    if s:
        candidates.append(s[:200])
    longest = max((ln.strip() for ln in (snippet or "").splitlines()),
                  key=len, default="")
    if longest and longest not in candidates:
        candidates.append(longest[:200])
    for c in candidates:
        try:
            quads = page.search_for(c, quads=True)
        except Exception:
            quads = []
        if quads:
            yield quads
            return
