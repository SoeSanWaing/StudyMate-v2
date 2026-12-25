"""Offline tests for the 503/vision-outage patch and page-number patch."""

from __future__ import annotations

import io
import sys
import types

import config
import preview
from store import clean_float_pages, normalise_page
from vision import notes


class _Http503(Exception):
    def __init__(self, msg="503 content safety screening is temporarily unavailable"):
        super().__init__(msg)
        self.status_code = 503


def _png(w: int, h: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), (245, 245, 245)).save(buf, format="PNG")
    return buf.getvalue()


def _make_multipage_pdf(n_pages: int = 10) -> bytes:
    """Build a minimal valid ``n_pages`` PDF (dependency-free)."""
    objs: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n_pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i in range(1, n_pages + 1):
        page_num = 4 + 2 * (i - 1)
        cont_num = page_num + 1
        stream = f"BT /F1 18 Tf 72 720 Td (Page {i}) Tj ET".encode("latin-1")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cont_num} 0 R >>".encode()
        )
        objs.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for idx, body in enumerate(objs, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode() + body + b"\nendobj\n")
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


# (1) Retry behaviour: 503 twice then succeed.
def test_vision_retries_503_twice_then_succeeds(monkeypatch):
    calls = []
    sleeps = []
    statuses = []
    monkeypatch.setattr(config, "VISION_RETRY_WAITS", [1, 2, 3])
    monkeypatch.setattr(config, "VISION_FALLBACK_MODELS", [])
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    class FakeClient:
        def available(self):
            return True

        def transcribe_image(self, prompt, image_bytes, *, mime, temperature, model=None):
            calls.append(model)
            if len(calls) <= 2:
                raise _Http503()
            return "recovered transcript"

    out = notes._vision_transcribe(
        FakeClient(), "prompt", b"img", on_status=statuses.append
    )
    assert out == "recovered transcript"
    assert len(calls) == 3
    assert sleeps == [1, 2]
    assert statuses  # retrying status emitted


# (2) VisionOutage stops remaining strips (no repeated failing call per strip).
def test_vision_outage_stops_remaining_strips(monkeypatch):
    calls = 0
    monkeypatch.setattr(config, "VISION_RETRY_WAITS", [0])
    monkeypatch.setattr(config, "VISION_FALLBACK_MODELS", [])
    monkeypatch.setattr("time.sleep", lambda _s: None)

    class Always503Client:
        def available(self):
            return True

        def transcribe_image(self, prompt, image_bytes, *, mime, temperature, model=None):
            nonlocal calls
            calls += 1
            raise _Http503()

    tall_png = _png(600, 3000)  # splits into multiple strips
    res = notes.transcribe_notes(tall_png, client=Always503Client())
    assert res["strips"] >= 2
    assert res.get("outage") is True
    assert res["used_fallback"] is True
    assert res["note"] == notes.VISION_OUTAGE_MESSAGE
    assert res["confidence"] == ""
    # Only the first strip attempted (1 initial + 1 retry), remaining strips skipped.
    assert calls == 2


# (3) No confidence label for empty transcript / failed tx; clear empty-check msg.
def test_empty_transcript_has_no_confidence_and_empty_check_message():
    assert notes.transcription_confidence("") == ("", "")
    assert notes.transcription_confidence("   \n\t  ") == ("", "")

    tx_fail = notes.transcribe_notes(b"unused", client=None)
    assert tx_fail["confidence"] == ""
    assert tx_fail["confidence_reason"] == ""

    chk = notes.check_notes(transcription="   ")
    assert chk["used_fallback"] is True
    assert chk["confidence"] == ""
    assert chk["note"] == "Nothing to check yet. Add your notes first."


# (4) Citation page 9.0 normalises to int 9 and renders index 8 of a 10-page PDF.
def test_page_float_normalises_to_int_and_renders_index_8(monkeypatch):
    p = normalise_page(9.0)
    assert p == 9 and isinstance(p, int)

    pdf = _make_multipage_pdf(10)
    accessed: list[int] = []

    if preview.available():
        import pymupdf

        real_open = pymupdf.open

        class _SpyDoc:
            def __init__(self, doc):
                self._doc = doc
                self.page_count = doc.page_count

            def __getitem__(self, idx):
                accessed.append(idx)
                return self._doc[idx]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self._doc.close()

        monkeypatch.setattr(pymupdf, "open", lambda **kw: _SpyDoc(real_open(**kw)))
        img = preview.render_page(pdf, p, zoom=0.5, source_id="src-10")
        assert img is not None and img.startswith(b"\x89PNG")
        assert accessed == [8]
    else:
        class _FakePix:
            def tobytes(self, fmt):
                return b"\x89PNGfake"

        class _FakePage:
            def get_pixmap(self, matrix=None):
                return _FakePix()

        class _FakeDoc:
            page_count = 10

            def __getitem__(self, idx):
                accessed.append(idx)
                return _FakePage()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

        fake_mod = types.SimpleNamespace(
            open=lambda **_kw: _FakeDoc(),
            Matrix=lambda z1, z2: (z1, z2),
        )
        monkeypatch.setitem(sys.modules, "pymupdf", fake_mod)
        img = preview.render_page(pdf, p, zoom=0.5, source_id="src-10")
        assert img == b"\x89PNGfake"
        assert accessed == [8]


# (5) History-cleanup regex turns "p.9.0" -> "p.9" without altering non-pages.
def test_clean_float_pages_regex():
    assert clean_float_pages("Lecture.pdf p.9.0") == "Lecture.pdf p.9"
    assert clean_float_pages("See (p.12.0) and p. 3.0.") == "See (p.12) and p. 3."
    assert clean_float_pages("score 9.0, p.9, p.9.05") == "score 9.0, p.9, p.9.05"
    assert clean_float_pages({"page": 9}) == {"page": 9}
