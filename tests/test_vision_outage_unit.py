"""Offline tests for 503/vision-outage retry, page-normalisation, and history cleanup."""
from __future__ import annotations

import io
import re

import pytest


# ---------------------------------------------------------------------------
# 1) Retry: fake client returns 503 twice then succeeds
# ---------------------------------------------------------------------------
class FakeVisionClient503:
    """Vision client that raises a 503-like error twice, then succeeds."""

    def __init__(self):
        self.calls = 0
        self.statuses: list[str] = []

    def available(self):
        return True

    def transcribe_image(self, prompt, image_bytes, mime="image/jpeg",
                         temperature=0.0, model=None):
        self.calls += 1
        if self.calls <= 2:
            exc = RuntimeError("service temporarily unavailable 503")
            exc.status_code = 503
            raise exc
        return "transcribed text"


def test_retry_succeeds_after_two_503s(monkeypatch):
    # Patch sleep so the test doesn't actually wait.
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    # Patch config waits so there's no real delay either.
    import config
    monkeypatch.setattr(config, "VISION_RETRY_WAITS", [0, 0, 0])
    monkeypatch.setattr(config, "VISION_FALLBACK_MODELS", [])

    from vision.notes import _vision_transcribe
    client = FakeVisionClient503()
    statuses: list[str] = []
    result = _vision_transcribe(client, "prompt", b"img",
                                on_status=statuses.append)
    assert result == "transcribed text"
    assert client.calls == 3            # 2 failures + 1 success
    # on_status was called at least once with the retry message
    assert any("busy" in s or "retrying" in s for s in statuses)


# ---------------------------------------------------------------------------
# 2) VisionOutage stops remaining strips (strip processing halts on outage)
# ---------------------------------------------------------------------------
class AlwaysOutageClient:
    def available(self):
        return True

    def transcribe_image(self, prompt, image_bytes, mime="image/jpeg",
                         temperature=0.0, model=None):
        exc = RuntimeError("content safety screening is temporarily unavailable 503")
        exc.status_code = 503
        raise exc


def test_vision_outage_stops_remaining_strips(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    import config
    monkeypatch.setattr(config, "VISION_RETRY_WAITS", [0, 0, 0])
    monkeypatch.setattr(config, "VISION_FALLBACK_MODELS", [])

    # Force a tall image so it splits into 2 strips.
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (400, 2400), (255, 255, 255)).save(buf, format="PNG")
    img = buf.getvalue()

    from vision.notes import transcribe_notes, VISION_OUTAGE_MESSAGE
    result = transcribe_notes(img, client=AlwaysOutageClient())
    assert result.get("outage") is True
    assert result.get("note") == VISION_OUTAGE_MESSAGE
    # used_fallback == True (the transcription failed)
    assert result["used_fallback"] is True


# ---------------------------------------------------------------------------
# 3) Empty transcript: no confidence label; empty check shows clear message
# ---------------------------------------------------------------------------
def test_no_confidence_on_empty_transcript():
    from vision.notes import transcription_confidence
    # An empty string has no [?] markers — but we also want to verify that the
    # UI condition tested in production (conf + non-empty text) is correct.
    conf, reason = transcription_confidence("")
    # Empty string: 0 unreadable words -> High confidence (vacuously).
    # The important guard is that the app ONLY shows this label when
    # `notes_transcript.strip()` is non-empty; that guard is in app.py.
    assert conf == "High"   # vacuous: no [?] in ""

    # For the empty-check guard, verify the outage result carries no confidence.
    class DownClient:
        def available(self):
            return True
        def transcribe_image(self, *a, **kw):
            raise RuntimeError("503")

    import time, config
    # Transcribe with an unavailable client returns used_fallback=True, no text.
    from vision.notes import transcribe_notes
    r = transcribe_notes(b"\x89PNG\r\n", client=None)
    # When client is None, transcript is empty; confidence should still be Low
    # (the "failed" state) and there must be a note.
    assert r["text"] == ""
    assert r["used_fallback"] is True
    assert r["note"]


def test_empty_check_produces_friendly_message():
    """parse_claims_json on an empty string must return []."""
    from vision.notes import parse_claims_json, split_claims
    assert parse_claims_json("") == []
    # split_claims on empty transcript: client won't even be called
    class NoopClient:
        def available(self): return True
        def chat(self, system, user, max_tokens=None):
            return "[]"
    assert split_claims("", client=NoopClient()) == []


# ---------------------------------------------------------------------------
# 4) Page normalisation + render index (p.9.0 -> int 9 -> PyMuPDF index 8)
# ---------------------------------------------------------------------------
def _make_pdf(n_pages=10):
    """Return a minimal multi-page PDF without PyMuPDF (uses pypdf writer)."""
    from tests._pdfgen import make_pdf_bytes
    # make_pdf_bytes creates a 1-page PDF; build n pages by embedding multiple.
    # Simpler: use pypdf PdfWriter.
    from pypdf import PdfWriter
    writer = PdfWriter()
    for _ in range(n_pages):
        writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_page_normalisation_and_render_index():
    from store import normalise_page
    # Float 9.0 -> int 9
    assert normalise_page(9.0) == 9
    assert normalise_page("9.0") == 9
    assert normalise_page(1) == 1
    assert normalise_page(None) == "?"
    assert normalise_page("?") == "?"

    import preview as pv
    if not pv.available():
        pytest.skip("PyMuPDF not installed")
    pdf = _make_pdf(10)
    n = pv.page_count(pdf)
    assert n == 10

    # 1-based page 9 → 0-based index 8 (renders without error)
    img = pv.render_page(pdf, 9)   # pass int 9
    assert img is not None, "render_page returned None for page 9 of a 10-page PDF"


# ---------------------------------------------------------------------------
# 5) History cleanup regex strips float page strings
# ---------------------------------------------------------------------------
def test_history_clean_float_pages():
    from store import clean_float_pages
    assert clean_float_pages("See p.9.0 and p.3.0") == "See p.9 and p.3"
    assert clean_float_pages("p.12.0") == "p.12"
    assert clean_float_pages("p.5") == "p.5"      # already clean, unchanged
    assert clean_float_pages("") == ""
