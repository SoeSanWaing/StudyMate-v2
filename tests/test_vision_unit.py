"""Tests for the handwritten-notes vision feature (mocked, offline).

Covers v2 Stage 1 behaviour: transcribe-only, scoping, the relevance gate, the
whole-page-mismatch rule, and the per-claim verdict rules (incl. the
Contradicted-needs-a-quote downgrade).
"""

import io

from vision.notes import (
    CHECK_THIS,
    CONTRADICTED,
    NOT_IN_SOURCES,
    SUPPORTED,
    UNREADABLE,
    check_notes,
    downscale_image,
    transcribe_notes,
    transcription_confidence,
)


def _make_png(w=2000, h=1500) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (w, h), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeStore:
    """Returns canned rows; honours the sources filter so scoping can be tested."""

    def __init__(self, rows):
        self._rows = rows

    def query(self, text, k=None, sources=None, owner_id=None, notebook_id=None):
        rows = self._rows
        if sources:
            rows = [r for r in rows if r.get("source_file") in sources]
        return rows[: (k or len(rows))]


class FakeClient:
    def __init__(self, vision_reply="Decision trees split data", chat_reply=""):
        self.vision_reply = vision_reply
        self.chat_reply = chat_reply
        self.available_flag = True
        self.last_user = None

    def available(self):
        return self.available_flag

    def vision(self, prompt, image_bytes, mime="image/png", max_tokens=None):
        return self.vision_reply

    def chat(self, system, user, model=None, temperature=None, max_tokens=None):
        self.last_user = user
        return self.chat_reply


ROWS = [
    {"text": "Decision trees split data by feature thresholds.",
     "source_file": "Decision_Trees.pdf", "page": 4, "distance": 0.4},
]


# --- image + transcription -------------------------------------------------
def test_downscale_shrinks_large_image():
    data, mime = downscale_image(_make_png(2000, 1500), max_px=512)
    from PIL import Image

    assert max(Image.open(io.BytesIO(data)).size) <= 512
    assert mime == "image/png"


def test_transcribe_returns_text_and_confidence():
    out = transcribe_notes(_make_png(300, 200), client=FakeClient())
    assert out["used_fallback"] is False
    assert "Decision trees" in out["text"]
    assert out["confidence"] in {"High", "Medium", "Low"}


def test_transcribe_without_client():
    out = transcribe_notes(_make_png(300, 200), client=None)
    assert out["used_fallback"] is True
    assert out["text"] == ""


def test_transcription_confidence_levels():
    assert transcription_confidence("all clear words here")[0] == "High"
    assert transcription_confidence("a [?] b c d e f g h i j k")[0] == "Medium"
    assert transcription_confidence("[?] [?] [?] word")[0] == "Low"


# --- checking: verdict rules ----------------------------------------------
def test_check_supported_claim():
    reply = "Supported | Trees split data by thresholds | split data by feature thresholds | 4"
    out = check_notes(store=FakeStore(ROWS), client=FakeClient(chat_reply=reply),
                      transcription="Trees split data by thresholds")
    assert out["page_mismatch"] is False
    assert len(out["claims"]) == 1
    assert out["claims"][0]["verdict"] == SUPPORTED
    assert out["citations"] == ["Decision_Trees.pdf p.4"]


def test_contradicted_with_quote_stays_contradicted():
    reply = "Contradicted | Trees never split data | split data by feature thresholds | 4"
    out = check_notes(store=FakeStore(ROWS), client=FakeClient(chat_reply=reply),
                      transcription="Trees never split data")
    assert out["claims"][0]["verdict"] == CONTRADICTED


def test_contradicted_without_quote_is_downgraded():
    # No quote (-) => must NOT remain "Contradicted" (PRD H6).
    reply = "Contradicted | Trees never split data | - | -"
    out = check_notes(store=FakeStore(ROWS), client=FakeClient(chat_reply=reply),
                      transcription="Trees never split data")
    assert out["claims"][0]["verdict"] == CHECK_THIS
    assert out["claims"][0]["verdict"] != CONTRADICTED


def test_not_in_sources_claim():
    reply = "Not in sources | The sky is blue | - | -"
    out = check_notes(store=FakeStore(ROWS), client=FakeClient(chat_reply=reply),
                      transcription="The sky is blue")
    assert out["claims"][0]["verdict"] == NOT_IN_SOURCES


def test_unreadable_claim_from_marker():
    reply = "Supported | the [?] splits data | some quote | 4"
    out = check_notes(store=FakeStore(ROWS), client=FakeClient(chat_reply=reply),
                      transcription="the [?] splits data")
    assert out["claims"][0]["verdict"] == UNREADABLE


# --- checking: scoping + page mismatch + gate ------------------------------
def test_page_mismatch_when_no_relevant_passages():
    # Gate drops the only row (relevance 0.02 << 0.15) => page does not match,
    # and NO per-claim report is produced (PRD H8).
    weak = [{"text": "unrelated", "source_file": "X.pdf", "page": 1, "distance": 0.98}]
    out = check_notes(store=FakeStore(weak), client=FakeClient(chat_reply="x"),
                      transcription="something off topic")
    assert out["page_mismatch"] is True
    assert out["claims"] == []
    assert "doesn't seem to match" in out["report"]


def test_check_scopes_to_selected_sources():
    rows = ROWS + [{"text": "Regression fits a line.",
                    "source_file": "Regression.pdf", "page": 2, "distance": 0.3}]
    client = FakeClient(chat_reply="Supported | x | split data by feature thresholds | 4")
    out = check_notes(store=FakeStore(rows), client=client,
                      transcription="trees", sources=["Decision_Trees.pdf"])
    # Only the scoped source may appear in citations.
    assert out["citations"] == ["Decision_Trees.pdf p.4"]
    assert "Regression.pdf" not in (client.last_user or "")


def test_check_transcription_fails_without_client():
    client = FakeClient()
    client.available_flag = False
    out = check_notes(_make_png(300, 200), store=FakeStore(ROWS), client=client)
    assert out["used_fallback"] is True
    assert out["transcription"] == ""
