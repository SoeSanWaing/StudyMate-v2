"""Stage 3 upload-pipeline tests: transactional ingest with rollback.

Uses MemoryStore (Supabase fake) + MemoryVectorStore (Pinecone fake), wired so
the data store deletes vectors on rollback via the injected store.
"""

from data_store import MemoryStore
from ingest.loader import PageText
from ingest.pipeline import ingest_pdf
from store import MemoryVectorStore


def _pages():
    return [PageText(source_file="Doc.pdf", page=1,
                     text="alpha beta gamma " * 60)]


def _wired():
    vstore = MemoryVectorStore()
    data = MemoryStore(vector_deleter=vstore)
    return data, vstore


def test_successful_ingest_writes_file_row_and_vectors():
    data, vstore = _wired()
    nb = data.get_or_create_default_notebook("ownerA")["id"]
    res = ingest_pdf(data, vstore, owner_id="ownerA", notebook_id=nb,
                     filename="Doc.pdf", file_bytes=b"%PDF-1.4 data", pages=_pages())
    assert res.ok and not res.duplicate
    assert res.chunks_added >= 1
    src = res.source
    # Supabase row saved with original filename + path convention.
    assert src["name"] == "Doc.pdf"
    assert src["file_path"] == f"ownerA/{nb}/{src['id']}.pdf"
    assert data.get_file("ownerA", src["file_path"]) == b"%PDF-1.4 data"
    # Vectors searchable, owner/notebook scoped.
    assert vstore.search("ownerA", nb, "alpha beta") != []


def test_duplicate_is_detected_and_not_reingested():
    data, vstore = _wired()
    nb = data.get_or_create_default_notebook("ownerA")["id"]
    body = b"same-bytes"
    first = ingest_pdf(data, vstore, owner_id="ownerA", notebook_id=nb,
                       filename="Doc.pdf", file_bytes=body, pages=_pages())
    again = ingest_pdf(data, vstore, owner_id="ownerA", notebook_id=nb,
                       filename="Doc.pdf", file_bytes=body, pages=_pages())
    assert first.ok and again.ok
    assert again.duplicate is True
    assert len(data.list_sources("ownerA", nb)) == 1


def test_rollback_when_vector_indexing_fails():
    data = MemoryStore()

    class BoomVStore(MemoryVectorStore):
        def add_chunks(self, *a, **k):
            raise RuntimeError("pinecone down")

    vstore = BoomVStore()
    data.vector_deleter = vstore
    nb = data.get_or_create_default_notebook("ownerA")["id"]
    res = ingest_pdf(data, vstore, owner_id="ownerA", notebook_id=nb,
                     filename="Doc.pdf", file_bytes=b"x", pages=_pages())
    assert res.ok is False
    assert res.error  # plain-language message
    # Rolled back: no row, no file left behind.
    assert data.list_sources("ownerA", nb) == []
    assert data.files == {}


def test_ingest_requires_login():
    data, vstore = _wired()
    res = ingest_pdf(data, vstore, owner_id="", notebook_id="",
                     filename="Doc.pdf", file_bytes=b"x", pages=_pages())
    assert res.ok is False
