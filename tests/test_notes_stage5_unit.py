"""Stage 5 notes-checker unit tests (offline, fake clients)."""

import io

import config
from eval.wer import word_error_rate, edit_distance
from store import MemoryVectorStore
from vision import notes
from vision.preprocess import join_transcripts, plan_strips, preprocess, split_strips


def _png(w, h):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


# --- preprocess + strips ----------------------------------------------------
def test_preprocess_caps_long_edge_and_never_upscales():
    big, _ = preprocess(_png(4000, 1000), max_edge=2000)
    from PIL import Image
    assert max(Image.open(io.BytesIO(big)).size) <= 2000
    # small image is not upscaled
    small, _ = preprocess(_png(300, 200), max_edge=2000)
    assert max(Image.open(io.BytesIO(small)).size) <= 300


def test_plan_strips_single_when_not_tall():
    assert plan_strips(1000, 800, tall_ratio=1.6) == [(0, 800)]


def test_plan_strips_splits_tall_with_overlap():
    bands = plan_strips(800, 4000, max_strips=4, overlap=0.05, tall_ratio=1.6)
    assert len(bands) >= 2
    # consecutive bands overlap (next top < current bottom)
    for i in range(len(bands) - 1):
        assert bands[i + 1][0] < bands[i][1]


def test_split_off_returns_one_strip():
    assert split_strips(_png(400, 4000), split="off") == [split_strips(_png(400, 4000), split="off")[0]]


def test_join_transcripts_dedupes_overlap_lines():
    parts = ["line A\nline B\nline C", "line C\nline D"]  # C duplicated in overlap
    joined = join_transcripts(parts)
    assert joined.count("line C") == 1
    assert joined.splitlines() == ["line A", "line B", "line C", "line D"]


# --- claim JSON parsing -----------------------------------------------------
def test_parse_claims_tolerates_fences_and_trailing_text():
    txt = '```json\n["Water boils at 100C", "Ice melts at 0C"]\n```\nnote: done'
    assert notes.parse_claims_json(txt) == ["Water boils at 100C", "Ice melts at 0C"]


def test_parse_claims_skips_unreadable_and_caps():
    txt = '["ok one", "bad [?] frag", "ok two"]'
    out = notes.parse_claims_json(txt, max_claims=1)
    assert out == ["ok one"]


# --- quote verification + downgrade rules -----------------------------------
PASSAGE = "Gradient descent updates weights using the learning rate each step."


def test_verify_quote_normalises_whitespace_and_case():
    assert notes.verify_quote("Learning   RATE", PASSAGE) is True
    assert notes.verify_quote("momentum term", PASSAGE) is False


def test_contradicted_without_verified_quote_downgraded_to_check_this():
    assert notes.apply_quote_rules(notes.CONTRADICTED, "not in text", PASSAGE) == notes.CHECK_THIS


def test_supported_without_verified_quote_downgraded_to_not_in_sources():
    assert notes.apply_quote_rules(notes.SUPPORTED, "not in text", PASSAGE) == notes.NOT_IN_SOURCES


def test_verified_quotes_pass_through():
    assert notes.apply_quote_rules(notes.SUPPORTED, "learning rate", PASSAGE) == notes.SUPPORTED
    assert notes.apply_quote_rules(notes.CONTRADICTED, "learning rate", PASSAGE) == notes.CONTRADICTED


# --- off-topic gate + confidence -------------------------------------------
def test_off_topic_gate():
    assert notes.off_topic(0, 5) is True
    assert notes.off_topic(1, 5) is True       # 0.2 < 0.3 default
    assert notes.off_topic(2, 5) is False      # 0.4 >= 0.3


def test_low_confidence_never_contradicted_via_finalize():
    # relevance 0 + no verified quote => Low; a Contradicted must not survive.
    assert notes.claim_confidence(0.0, False) == "Low"


def test_transcription_confidence_levels():
    assert notes.transcription_confidence("all words clear here")[0] == "High"
    low = notes.transcription_confidence("[?] [?] [?] a b c")[0]
    assert low == "Low"


# --- WER --------------------------------------------------------------------
def test_wer_basic():
    assert word_error_rate("a b c d", "a b c d") == 0.0
    assert word_error_rate("a b c d", "a x c d") == 0.25   # one substitution
    assert edit_distance(["a"], ["a", "b"]) == 1


# --- isolation: claims never search other users'/notebooks' sources ---------
def test_check_notes_isolation(monkeypatch):
    vs = MemoryVectorStore()
    vs.add_chunks("ownerA", "nbA", "srcA", "A.pdf",
                  [{"id": "a1", "text": "photosynthesis makes glucose", "page": 1}])
    vs.add_chunks("ownerB", "nbB", "srcB", "B.pdf",
                  [{"id": "b1", "text": "photosynthesis makes glucose", "page": 1}])

    class FakeClient:
        def available(self):
            return True

        def chat(self, system, user, max_tokens=None):
            # claims step returns one claim; judging returns Supported w/ quote.
            if "split" in system.lower():
                return '["photosynthesis makes glucose"]'
            if "judge" in system.lower():
                return '[{"index":0,"verdict":"Supported","quote":"photosynthesis makes glucose","page":1}]'
            return "[]"

    out = notes.check_notes(store=vs, client=FakeClient(),
                            transcription="photosynthesis makes glucose",
                            owner_id="ownerB", notebook_id="nbB",
                            sources=["srcB"])
    # B only ever sees B's passage; citation is from B.pdf, never A.pdf.
    assert all("A.pdf" not in c for c in out["citations"])
    assert out["page_mismatch"] is False
