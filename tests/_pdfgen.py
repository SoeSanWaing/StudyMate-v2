"""Tiny, dependency-free PDF generator for tests.

Builds a minimal one-page PDF whose text is extractable by ``pypdf`` (already in
requirements.txt). This lets tests create a throwaway PDF in a temp folder at
run time, so NO test depends on files in data/ or on any copyrighted material.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List


def make_pdf_bytes(lines: List[str]) -> bytes:
    """Return bytes of a 1-page PDF containing the given text lines."""
    parts = ["BT", "/F1 18 Tf", "72 720 Td", "16 TL"]
    for ln in lines:
        safe = ln.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        parts.append(f"({safe}) Tj")
        parts.append("T*")
    parts.append("ET")
    stream = "\n".join(parts).encode("latin-1")

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(buf.tell())
        buf.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref_pos = buf.tell()
    buf.write(b"xref\n")
    buf.write(f"0 {len(objs) + 1}\n".encode())
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(b"trailer\n")
    buf.write(f"<< /Size {len(objs) + 1} /Root 1 0 R >>\n".encode())
    buf.write(b"startxref\n")
    buf.write(f"{xref_pos}\n".encode())
    buf.write(b"%%EOF")
    return buf.getvalue()


def write_pdf(path: str | Path, lines: List[str]) -> Path:
    """Write a tiny PDF to ``path`` and return it."""
    path = Path(path)
    path.write_bytes(make_pdf_bytes(lines))
    return path
