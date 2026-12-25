"""Stage 4 tests: notebook CRUD helpers, per-notebook history, preview fallback.

All offline using MemoryStore; preview is tested only for its graceful fallback
(PyMuPDF may be absent).
"""

from data_store import MemoryStore
import preview


def test_notebook_crud_and_counts():
    s = MemoryStore()
    a = s.create_notebook("own", "Networking")
    b = s.create_notebook("own", "Biology")
    assert {n["name"] for n in s.list_notebooks("own")} == {"Networking", "Biology"}
    # source count per notebook
    s.add_source("own", a["id"], "n1.pdf", b"x", page_count=2)
    assert s.count_sources("own", a["id"]) == 1
    assert s.count_sources("own", b["id"]) == 0
    # rename
    assert s.rename_notebook("own", a["id"], "Networks 101") is True
    assert next(n for n in s.list_notebooks("own") if n["id"] == a["id"])["name"] == "Networks 101"


def test_rename_and_delete_are_owner_scoped():
    s = MemoryStore()
    a = s.create_notebook("ownerA", "A")
    assert s.rename_notebook("ownerB", a["id"], "hacked") is False
    assert s.delete_notebook("ownerB", a["id"]) is False
    assert s.list_notebooks("ownerA")  # still there


def test_delete_notebook_cascades_sources_and_messages():
    s = MemoryStore()
    nb = s.create_notebook("own", "NB")
    s.add_source("own", nb["id"], "n1.pdf", b"x", page_count=1)
    s.add_message("own", nb["id"], "user", "hi")
    s.add_message("own", nb["id"], "assistant", "hello")
    assert s.delete_notebook("own", nb["id"]) is True
    assert s.list_sources("own", nb["id"]) == []
    assert s.list_messages("own", nb["id"]) == []


def test_messages_are_per_notebook():
    s = MemoryStore()
    a = s.create_notebook("own", "A")
    b = s.create_notebook("own", "B")
    s.add_message("own", a["id"], "user", "in A")
    assert [m["content"] for m in s.list_messages("own", a["id"])] == ["in A"]
    assert s.list_messages("own", b["id"]) == []


def test_touch_notebook_sets_opened_at():
    s = MemoryStore()
    nb = s.create_notebook("own", "NB")
    assert "opened_at" not in nb
    s.touch_notebook("own", nb["id"])
    assert s.notebooks[nb["id"]].get("opened_at")


def test_get_source_owner_scoped():
    s = MemoryStore()
    nb = s.create_notebook("own", "NB")
    src = s.add_source("own", nb["id"], "n.pdf", b"x", page_count=1)
    assert s.get_source("own", src["id"])["name"] == "n.pdf"
    assert s.get_source("other", src["id"]) is None


def test_preview_fallbacks_when_bytes_bad():
    # Without a real PDF, render/thumbnails must not raise; return None/empty.
    assert preview.render_page(b"not a pdf", 1) is None
    assert preview.thumbnails(b"not a pdf") == []
    assert preview.page_count(b"not a pdf") == 0
    assert isinstance(preview.available(), bool)
