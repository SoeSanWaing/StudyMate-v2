"""Stage 3 isolation tests for store.py (PRD 8.2 isolation rules).

Uses the in-memory MemoryVectorStore, which implements the SAME interface and
isolation semantics as the Pinecone backend, so these run offline. No user may
ever see, search, cite, list or delete another user's material.
"""

import pytest

from store import IsolationError, MemoryVectorStore

CH_A = [{"id": "a1", "text": "photosynthesis converts light to sugar", "page": 1}]
CH_B = [{"id": "b1", "text": "the french revolution began in 1789", "page": 1}]


def _seed():
    s = MemoryVectorStore()
    s.add_chunks("ownerA", "nbA", "srcA", "Bio.pdf", CH_A)
    s.add_chunks("ownerB", "nbB", "srcB", "History.pdf", CH_B)
    return s


def test_user_a_chunks_never_appear_in_user_b_search():
    s = _seed()
    # B searches for A's EXACT text -> must get nothing (A is isolated).
    hits = s.search("ownerB", "nbB", "photosynthesis converts light to sugar")
    assert hits == []
    # A can find A's own content.
    hits_a = s.search("ownerA", "nbA", "photosynthesis light sugar")
    assert hits_a and hits_a[0]["source_file"] == "Bio.pdf"


def test_b_cannot_delete_a_source():
    s = _seed()
    # B tries to delete A's source id under B's own scope -> removes nothing.
    removed = s.delete_source("ownerB", "nbB", "srcA")
    assert removed == 0
    # A's content still searchable by A.
    assert s.search("ownerA", "nbA", "photosynthesis") != []


def test_empty_owner_or_notebook_is_rejected():
    s = MemoryVectorStore()
    with pytest.raises(IsolationError):
        s.search("", "nbA", "x")
    with pytest.raises(IsolationError):
        s.search("ownerA", "", "x")
    with pytest.raises(IsolationError):
        s.add_chunks("", "nbA", "srcA", "n", CH_A)
    with pytest.raises(IsolationError):
        s.delete_source("ownerA", "", "srcA")
    with pytest.raises(IsolationError):
        s.delete_notebook("", "nbA")
    with pytest.raises(IsolationError):
        s.delete_all_for_owner("")


def test_delete_source_removes_only_that_source():
    s = MemoryVectorStore()
    s.add_chunks("ownerA", "nbA", "srcA", "A.pdf", [{"id": "a1", "text": "alpha", "page": 1}])
    s.add_chunks("ownerA", "nbA", "srcB", "B.pdf", [{"id": "b1", "text": "beta", "page": 1}])
    removed = s.delete_source("ownerA", "nbA", "srcA")
    assert removed == 1
    # srcB survives; srcA gone.
    names = s.list_sources("ownerA", "nbA")
    assert names == ["B.pdf"]
    assert s.search("ownerA", "nbA", "alpha") == []
    assert s.search("ownerA", "nbA", "beta") != []


def test_library_list_for_b_is_empty_when_only_a_uploaded():
    s = MemoryVectorStore()
    s.add_chunks("ownerA", "nbA", "srcA", "A.pdf", CH_A)
    assert s.list_sources("ownerB", "nbB") == []
    assert s.list_sources("ownerA", "nbA") == ["A.pdf"]


def test_source_scope_filters_within_a_notebook():
    s = MemoryVectorStore()
    s.add_chunks("ownerA", "nbA", "srcA", "A.pdf", [{"id": "a1", "text": "alpha term", "page": 1}])
    s.add_chunks("ownerA", "nbA", "srcB", "B.pdf", [{"id": "b1", "text": "alpha term", "page": 1}])
    hits = s.search("ownerA", "nbA", "alpha term", source_ids=["srcA"])
    assert hits and all(h["source_id"] == "srcA" for h in hits)


def test_delete_notebook_and_owner_scoped():
    s = _seed()
    assert s.delete_notebook("ownerA", "nbA") == 1
    assert s.list_sources("ownerA", "nbA") == []
    assert s.list_sources("ownerB", "nbB") == ["History.pdf"]  # B untouched
    assert s.delete_all_for_owner("ownerB") == 1
    assert s.search("ownerB", "nbB", "french revolution") == []


def test_query_adapter_requires_scope():
    s = MemoryVectorStore()
    with pytest.raises(IsolationError):
        s.query("anything", owner_id="", notebook_id="nbA")
