"""Tests for PDF loading + chunking (citations preserved)."""

from ingest.chunker import Chunk, chunk_pages
from ingest.loader import PageText, _clean, load_dir


def test_clean_collapses_blank_lines():
    raw = "Title\n\n\n\nBody line\n   \n\nEnd"
    out = _clean(raw)
    assert "Title" in out and "Body line" in out and "End" in out
    assert "\n\n\n" not in out


def test_chunk_preserves_citation():
    pages = [PageText(source_file="Deck.pdf", page=3, text="word " * 500)]
    chunks = chunk_pages(pages, size=200, overlap=40)
    assert len(chunks) > 1
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.source_file == "Deck.pdf"
        assert c.page == 3
        assert c.citation() == "Deck.pdf p.3"
        assert c.metadata() == {"source_file": "Deck.pdf", "page": 3}


def test_chunk_overlap_and_ids_unique():
    pages = [PageText(source_file="A.pdf", page=1, text="abcdefghij " * 100)]
    chunks = chunk_pages(pages, size=120, overlap=30)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))  # ids unique


def test_id_prefix_namespaces():
    pages = [PageText(source_file="A.pdf", page=1, text="hello world " * 50)]
    chunks = chunk_pages(pages, size=80, overlap=10, id_prefix="upload")
    assert all(c.id.startswith("upload:") for c in chunks)


def test_empty_pages_yield_no_chunks():
    assert chunk_pages([]) == []


def test_generated_pdf_loads_and_chunks(tmp_path):
    """Integration: a PDF created at test time loads and chunks with citations.

    Creates a tiny throwaway PDF in a temp folder (no dependency on data/ or any
    copyrighted slides), then runs it through the real loader + chunker.
    """
    from tests._pdfgen import write_pdf

    slides = tmp_path / "slides"
    slides.mkdir()
    write_pdf(slides / "Sample.pdf",
              ["decision trees split data by feature thresholds"] * 40)

    pages = load_dir(slides)
    assert len(pages) > 0
    chunks = chunk_pages(pages)
    assert len(chunks) >= len(pages)
    # Every chunk has a real citation pointing at the generated file.
    assert all(c.source_file == "Sample.pdf" and c.page >= 1 for c in chunks)
