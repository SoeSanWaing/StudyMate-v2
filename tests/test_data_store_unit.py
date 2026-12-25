"""Tests for the data-access layer: owner isolation + cascade deletes (PRD 8.2/D2).

Uses the in-memory MemoryStore (same interface as SupabaseStore) with a fake
vector deleter, so nothing touches the network.
"""

from data_store import MemoryStore, storage_path


class FakeVectorDeleter:
    def __init__(self):
        self.calls = []

    def delete_by_source(self, owner_id, notebook_id, source_id):
        self.calls.append(("source", owner_id, notebook_id, source_id))
        return 1

    def delete_by_notebook(self, owner_id, notebook_id):
        self.calls.append(("notebook", owner_id, notebook_id))
        return 1

    def delete_by_owner(self, owner_id):
        self.calls.append(("owner", owner_id))
        return 1


def _store():
    vd = FakeVectorDeleter()
    return MemoryStore(vector_deleter=vd), vd


def test_storage_path_convention():
    assert storage_path("own", "nb", "src", "pdf") == "own/nb/src.pdf"
    assert storage_path("own", "nb", "src", ".PDF") == "own/nb/src.pdf"
    assert storage_path("own", "nb", "src", "") == "own/nb/src.bin"


def test_source_saves_name_and_path():
    s, _ = _store()
    s.create_notebook("A", "NB")
    nb = s.list_notebooks("A")[0]
    src = s.add_source("A", nb["id"], "My Lecture.pdf", b"%PDF-1.4", page_count=3)
    assert src["name"] == "My Lecture.pdf"                       # original filename
    assert src["file_path"] == f"A/{nb['id']}/{src['id']}.pdf"   # path convention
    assert s.get_file("A", src["file_path"]) == b"%PDF-1.4"


def test_owner_cannot_see_other_users_data():
    s, _ = _store()
    nb_a = s.create_notebook("A", "A-notebook")
    s.create_notebook("B", "B-notebook")
    s.add_source("A", nb_a["id"], "a.pdf", b"x", page_count=1)
    assert [n["name"] for n in s.list_notebooks("A")] == ["A-notebook"]
    assert [n["name"] for n in s.list_notebooks("B")] == ["B-notebook"]
    # B cannot list A's sources.
    assert s.list_sources("B", nb_a["id"]) == []


def test_owner_cannot_read_other_users_file():
    s, _ = _store()
    nb = s.create_notebook("A", "NB")
    src = s.add_source("A", nb["id"], "a.pdf", b"secret", page_count=1)
    assert s.get_file("B", src["file_path"]) is None  # wrong owner prefix
    assert s.get_file("A", src["file_path"]) == b"secret"


def test_delete_source_removes_vectors_and_file():
    s, vd = _store()
    nb = s.create_notebook("A", "NB")
    src = s.add_source("A", nb["id"], "a.pdf", b"x", page_count=1)
    assert s.delete_source("A", src["id"]) is True
    assert s.list_sources("A", nb["id"]) == []
    assert s.get_file("A", src["file_path"]) is None
    assert ("source", "A", nb["id"], src["id"]) in vd.calls


def test_delete_source_rejects_wrong_owner():
    s, vd = _store()
    nb = s.create_notebook("A", "NB")
    src = s.add_source("A", nb["id"], "a.pdf", b"x", page_count=1)
    assert s.delete_source("B", src["id"]) is False  # not B's source
    assert s.list_sources("A", nb["id"]) != []       # still there
    assert vd.calls == []


def test_delete_notebook_cascades():
    s, vd = _store()
    nb = s.create_notebook("A", "NB")
    s.add_source("A", nb["id"], "a.pdf", b"x", page_count=1)
    s.add_message("A", nb["id"], "user", "hi")
    assert s.delete_notebook("A", nb["id"]) is True
    assert s.list_notebooks("A") == []
    assert s.list_sources("A", nb["id"]) == []
    assert s.list_messages("A", nb["id"]) == []
    assert ("notebook", "A", nb["id"]) in vd.calls


def test_delete_account_removes_everything_and_vectors():
    s, vd = _store()
    nb = s.create_notebook("A", "NB")
    src = s.add_source("A", nb["id"], "a.pdf", b"x", page_count=2)
    s.add_message("A", nb["id"], "user", "hi")
    assert s.delete_account("A") is True
    assert s.list_notebooks("A") == []
    assert s.get_file("A", src["file_path"]) is None
    assert ("owner", "A") in vd.calls


def test_duplicate_detection_by_hash():
    s, _ = _store()
    nb = s.create_notebook("A", "NB")
    s.add_source("A", nb["id"], "a.pdf", b"x", page_count=1, content_hash="abc")
    found = s.find_source_by_hash("A", nb["id"], "abc")
    assert found is not None
    assert s.find_source_by_hash("B", nb["id"], "abc") is None  # scoped to owner


def test_count_pages_is_per_owner():
    s, _ = _store()
    nb_a = s.create_notebook("A", "NB")
    nb_b = s.create_notebook("B", "NB")
    s.add_source("A", nb_a["id"], "a.pdf", b"x", page_count=5)
    s.add_source("B", nb_b["id"], "b.pdf", b"y", page_count=9)
    assert s.count_pages("A") == 5
    assert s.count_pages("B") == 9
