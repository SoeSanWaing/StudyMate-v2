"""Image preprocessing + strip splitting for the notes checker (PRD 6.6).

Pure, offline-testable functions (Pillow only). Preprocessing fixes EXIF
rotation, converts to grayscale, boosts contrast, caps the long edge (never
upscales) and re-encodes as JPEG. Tall pages are split into overlapping
horizontal strips so each is transcribed clearly, then the transcripts are
joined with overlap-duplicate lines removed.
"""

from __future__ import annotations

import io
import logging
from typing import List, Tuple

import config

logger = logging.getLogger("studymate")

JPEG_MIME = "image/jpeg"


def preprocess(image_bytes: bytes, *, max_edge: int = None,
               quality: int = 85) -> Tuple[bytes, str]:
    """Return (jpeg_bytes, mime). Fixes rotation, grayscale, contrast, cap edge.

    Never upscales. Falls back to the original bytes if Pillow can't process it.
    """
    max_edge = config.NOTES_MAX_EDGE if max_edge is None else max_edge
    try:
        from PIL import Image, ImageOps

        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)        # honour EXIF rotation
        img = ImageOps.grayscale(img)             # to L
        img = ImageOps.autocontrast(img)          # boost contrast
        w, h = img.size
        longest = max(w, h)
        if longest > max_edge:                    # cap, never upscale
            scale = max_edge / float(longest)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue(), JPEG_MIME
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("preprocess failed (%s); using original", e)
        return image_bytes, JPEG_MIME


def _image_size(image_bytes: bytes) -> Tuple[int, int]:
    from PIL import Image
    with Image.open(io.BytesIO(image_bytes)) as im:
        return im.size  # (w, h)


def plan_strips(width: int, height: int, *, max_strips: int = None,
                overlap: float = None, tall_ratio: float = None,
                split: str = None) -> List[Tuple[int, int]]:
    """Return a list of (top, bottom) pixel bands covering the image.

    One band (the whole image) when the page isn't tall enough or split is off.
    Otherwise up to ``max_strips`` bands with ~``overlap`` fractional overlap.
    """
    max_strips = config.NOTES_MAX_STRIPS if max_strips is None else max_strips
    overlap = config.NOTES_STRIP_OVERLAP if overlap is None else overlap
    tall_ratio = config.NOTES_TALL_RATIO if tall_ratio is None else tall_ratio
    split = config.NOTES_SPLIT if split is None else split

    if split == "off" or height <= 0 or width <= 0:
        return [(0, height)]
    if height / float(width) < tall_ratio or max_strips <= 1:
        return [(0, height)]

    n = min(max_strips, max(2, round(height / float(width))))
    base = height / float(n)
    ov = int(base * overlap)
    bands: List[Tuple[int, int]] = []
    for i in range(n):
        top = max(0, int(i * base) - ov)
        bottom = min(height, int((i + 1) * base) + ov)
        bands.append((top, bottom))
    return bands


def split_strips(image_bytes: bytes, *, max_strips: int = None,
                 overlap: float = None, tall_ratio: float = None,
                 split: str = None, shift: int = 0) -> List[bytes]:
    """Crop the image into horizontal strips (JPEG). ``shift`` nudges the band
    boundaries (used by careful mode's second pass). One strip if not tall."""
    try:
        from PIL import Image

        w, h = _image_size(image_bytes)
        bands = plan_strips(w, h, max_strips=max_strips, overlap=overlap,
                            tall_ratio=tall_ratio, split=split)
        if len(bands) == 1:
            return [image_bytes]
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        out: List[bytes] = []
        for (top, bottom) in bands:
            top = max(0, min(h, top + shift))
            bottom = max(top + 1, min(h, bottom + shift))
            crop = img.crop((0, top, w, bottom))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=85)
            out.append(buf.getvalue())
        return out
    except Exception as e:  # pragma: no cover
        logger.warning("split_strips failed (%s); using whole image", e)
        return [image_bytes]


def _norm_line(s: str) -> str:
    return " ".join(s.lower().split())


def join_transcripts(parts: List[str]) -> str:
    """Join strip transcripts, dropping lines duplicated across the overlap.

    A line that already appeared (normalised) in the running output is skipped,
    so the ~5% overlap between strips doesn't repeat lines.
    """
    seen = set()
    out: List[str] = []
    for part in parts:
        for raw in (part or "").splitlines():
            line = raw.rstrip()
            key = _norm_line(line)
            if not key:
                # keep a single blank line, collapse runs
                if out and out[-1] == "":
                    continue
                out.append("")
                continue
            if key in seen:
                continue
            seen.add(key)
            out.append(line)
    return "\n".join(out).strip()
