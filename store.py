"""The ONLY module that touches Pinecone (PRD 8.2 isolation rule #1).

StudyMate v2 stores every user's note chunks in ONE Pinecone document index
(`studymate`) and ONE namespace (`notes`) with integrated embedding: the app
sends plain TEXT in the `chunk_text` field and Pinecone embeds it
(text-embedding-3-large @1024, cosine). Isolation between users comes from
METADATA FILTERS, not separate namespaces (the free plan caps namespaces at
100). Therefore:

- Every search/fetch/delete ALWAYS filters by both `owner_id` AND `notebook_id`.
- `owner_id` must come from the server-side login session (never user input);
  this module just refuses empty values as a last line of defence.
- No other module may hold a Pinecone handle.

Record fields (PRD 8.2): `_id`, `chunk_text`, `owner_id`, `notebook_id`,
`source_id`, `source_name`, `page`, `source_type`, `created_at`.

Two interchangeable backends behind one interface:
- `PineconeStore` — the real hosted index (document API, SDK >= 10.1 / verified
  on 11.0.0 in v1: `index.documents.upsert/search/fetch/delete` + `EmbedQuery`).
- `MemoryVectorStore` — in-memory fake with identical isolation semantics, used
  by tests and offline dev. `make_store()` picks Pinecone when a key is set.

The class also implements the `VectorDeleter` methods
(`delete_by_source/notebook/owner`) so `data_store.py` can call it on cascade
deletes without importing Pinecone itself.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Dict, List, Optional

import config

logger = logging.getLogger("studymate")

TEXT_FIELD = "chunk_text"
NAMESPACE = config.PINECONE_NAMESPACE  # "notes"
_FIELDS = ["chunk_text", "source_id", "source_name", "page", "source_type"]


class IsolationError(ValueError):
    """Raised when a call is missing the owner_id/notebook_id it must filter by."""


def _require(owner_id: str, notebook_id: str) -> None:
    """Refuse any call that lacks the identifiers every query must filter by."""
    if not owner_id or not str(owner_id).strip():
        raise IsolationError("owner_id is required and must be non-empty")
    if not notebook_id or not str(notebook_id).strip():
        raise IsolationError("notebook_id is required and must be non-empty")


def _scope_filter(owner_id: str, notebook_id: str,
                  source_ids: Optional[List[str]] = None) -> dict:
    """Build the metadata filter that scopes a query to this owner + notebook.

    Adds an optional ``source_id`` restriction (the document selector). The
    owner_id + notebook_id terms are ALWAYS present.
    """
    terms = [{"owner_id": {"$eq": owner_id}}, {"notebook_id": {"$eq": notebook_id}}]
    if source_ids:
        terms.append({"source_id": {"$in": list(source_ids)}})
    return {"$and": terms}


def _batched(items: List, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def normalise_page(value):
    """Pinecone returns numeric metadata as floats (9.0). Coerce a page to a
    plain int so no float page number ever leaves store.py. Non-numeric -> "?"."""
    if value is None or value == "":
        return "?"
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return "?"


_FLOAT_PAGE_RE = re.compile(r"(p\.\s*\d+)\.0\b")


def clean_float_pages(text):
    """Clean saved float page strings such as 'p.9.0' -> 'p.9' (no DB change)."""
    if not isinstance(text, str):
        return text
    return _FLOAT_PAGE_RE.sub(r"\1", text)


# ===========================================================================
# In-memory backend (tests + offline dev). Same isolation guarantees.
# ===========================================================================
class MemoryVectorStore:
    """A tiny, deterministic vector store with owner/notebook isolation.

    "Relevance" is a word-overlap score so retrieval ordering is testable with
    no network and no embedding model.
    """

    def __init__(self):
        # records: list of dicts with all record fields + text.
        self._records: List[dict] = []

    # -- isolation-checked primitives -------------------------------------
    def add_chunks(self, owner_id: str, notebook_id: str, source_id: str,
                   source_name: str, chunks: List[dict], *,
                   source_type: str = "pdf", progress=None) -> int:
        _require(owner_id, notebook_id)
        if not source_id:
            raise IsolationError("source_id is required to add chunks")
        added = 0
        for c in chunks:
            self._records.append({
                "_id": c.get("id") or f"{source_id}:{added}",
                TEXT_FIELD: c.get("text", ""),
                "owner_id": owner_id, "notebook_id": notebook_id,
                "source_id": source_id, "source_name": source_name,
                "page": c.get("page", 0), "source_type": source_type,
                "created_at": time.time(),
            })
            added += 1
        if progress:
            progress(1, 1)
        return added

    def _overlap(self, q: str, text: str) -> float:
        qa = set(q.lower().split())
        ta = set((text or "").lower().split())
        if not qa or not ta:
            return 0.0
        return len(qa & ta) / float(len(qa))

    def search(self, owner_id: str, notebook_id: str, query: str, *,
               k: Optional[int] = None,
               source_ids: Optional[List[str]] = None) -> List[dict]:
        _require(owner_id, notebook_id)
        k = config.TOP_K if k is None else k
        rows = [r for r in self._records
                if r["owner_id"] == owner_id and r["notebook_id"] == notebook_id]
        if source_ids:
            allow = set(source_ids)
            rows = [r for r in rows if r["source_id"] in allow]
        scored = [(self._overlap(query, r[TEXT_FIELD]), r) for r in rows]
        scored.sort(key=lambda t: t[0], reverse=True)
        out = []
        for score, r in scored[:k]:
            out.append({
                "text": r[TEXT_FIELD], "source_id": r["source_id"],
                "source_file": r["source_name"], "page": normalise_page(r["page"]),
                "distance": 1.0 - score,
            })
        return out

    def list_sources(self, owner_id: str, notebook_id: str) -> List[str]:
        _require(owner_id, notebook_id)
        names = {r["source_name"] for r in self._records
                 if r["owner_id"] == owner_id and r["notebook_id"] == notebook_id}
        return sorted(names)

    def delete_source(self, owner_id: str, notebook_id: str, source_id: str) -> int:
        _require(owner_id, notebook_id)
        before = len(self._records)
        self._records = [r for r in self._records if not (
            r["owner_id"] == owner_id and r["notebook_id"] == notebook_id
            and r["source_id"] == source_id)]
        return before - len(self._records)

    def delete_notebook(self, owner_id: str, notebook_id: str) -> int:
        _require(owner_id, notebook_id)
        before = len(self._records)
        self._records = [r for r in self._records if not (
            r["owner_id"] == owner_id and r["notebook_id"] == notebook_id)]
        return before - len(self._records)

    def delete_all_for_owner(self, owner_id: str) -> int:
        if not owner_id or not str(owner_id).strip():
            raise IsolationError("owner_id is required and must be non-empty")
        before = len(self._records)
        self._records = [r for r in self._records if r["owner_id"] != owner_id]
        return before - len(self._records)

    # -- adapters ----------------------------------------------------------
    def query(self, question: str, *, k: Optional[int] = None, sources=None,
              owner_id: str = "", notebook_id: str = "") -> List[dict]:
        """Retriever-facing adapter (owner/notebook REQUIRED here)."""
        return self.search(owner_id, notebook_id, question, k=k, source_ids=sources)

    # VectorDeleter protocol (for data_store cascade deletes).
    def delete_by_source(self, owner_id, notebook_id, source_id):
        return self.delete_source(owner_id, notebook_id, source_id)

    def delete_by_notebook(self, owner_id, notebook_id):
        return self.delete_notebook(owner_id, notebook_id)

    def delete_by_owner(self, owner_id):
        return self.delete_all_for_owner(owner_id)


# ===========================================================================
# Pinecone backend (hosted, document index with integrated embedding).
# ===========================================================================
class PineconeStore:
    def __init__(self, index_name: Optional[str] = None):
        from pinecone import Pinecone

        self.index_name = index_name or config.PINECONE_INDEX
        self.namespace = NAMESPACE
        self._pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self._index = self._pc.Index(self.index_name)

    def add_chunks(self, owner_id: str, notebook_id: str, source_id: str,
                   source_name: str, chunks: List[dict], *,
                   source_type: str = "pdf", progress=None) -> int:
        _require(owner_id, notebook_id)
        if not source_id:
            raise IsolationError("source_id is required to add chunks")
        now = time.time()
        added = 0
        batches = list(_batched(chunks, max(1, config.EMBED_BATCH_SIZE)))
        for bi, batch in enumerate(batches, start=1):
            documents = [{
                "_id": c.get("id") or f"{source_id}:{i}",
                TEXT_FIELD: c.get("text", ""),
                "owner_id": owner_id, "notebook_id": notebook_id,
                "source_id": source_id, "source_name": source_name,
                "page": c.get("page", 0), "source_type": source_type,
                "created_at": now,
            } for i, c in enumerate(batch)]
            resp = self._index.documents.upsert(
                namespace=self.namespace, documents=documents)
            added += int(getattr(resp, "upserted_count", 0) or len(batch))
            if progress:
                progress(bi, len(batches))
        return added

    def search(self, owner_id: str, notebook_id: str, query: str, *,
               k: Optional[int] = None,
               source_ids: Optional[List[str]] = None) -> List[dict]:
        _require(owner_id, notebook_id)
        from pinecone import EmbedQuery

        k = config.TOP_K if k is None else k
        flt = _scope_filter(owner_id, notebook_id, source_ids)
        try:
            res = self._index.documents.search(
                namespace=self.namespace, top_k=k,
                score_by=[EmbedQuery(field=TEXT_FIELD, query=query)],
                include_fields=_FIELDS, filter=flt)
            matches = res.matches
        except Exception as e:
            logger.warning("Pinecone search failed: %s", e)
            return []
        out: List[dict] = []
        for m in matches:
            out.append({
                "text": m.get(TEXT_FIELD) or "",
                "source_id": m.get("source_id") or "",
                "source_file": m.get("source_name") or "?",
                "page": normalise_page(m.get("page")),  # int, never a float
                "distance": 1.0 - float(getattr(m, "score", 0.0) or 0.0),
            })
        return out

    def list_sources(self, owner_id: str, notebook_id: str) -> List[str]:
        """Best-effort source names from the index (the UI prefers Supabase)."""
        _require(owner_id, notebook_id)
        from pinecone import EmbedQuery

        try:
            res = self._index.documents.search(
                namespace=self.namespace, top_k=1000,
                score_by=[EmbedQuery(field=TEXT_FIELD, query="notes")],
                include_fields=["source_name"],
                filter=_scope_filter(owner_id, notebook_id))
            names = {m.get("source_name") for m in res.matches}
            return sorted(n for n in names if n)
        except Exception as e:
            logger.debug("list_sources failed: %s", e)
            return []

    def _delete(self, flt: dict) -> int:
        try:
            self._index.documents.delete(namespace=self.namespace, filter=flt)
            return 1  # count not returned by delete-by-filter
        except Exception as e:
            logger.warning("Pinecone delete failed: %s", e)
            return 0

    def delete_source(self, owner_id: str, notebook_id: str, source_id: str) -> int:
        _require(owner_id, notebook_id)
        if not source_id:
            raise IsolationError("source_id is required to delete a source")
        flt = {"$and": [{"owner_id": {"$eq": owner_id}},
                        {"notebook_id": {"$eq": notebook_id}},
                        {"source_id": {"$eq": source_id}}]}
        return self._delete(flt)

    def delete_notebook(self, owner_id: str, notebook_id: str) -> int:
        _require(owner_id, notebook_id)
        return self._delete(_scope_filter(owner_id, notebook_id))

    def delete_all_for_owner(self, owner_id: str) -> int:
        if not owner_id or not str(owner_id).strip():
            raise IsolationError("owner_id is required and must be non-empty")
        return self._delete({"owner_id": {"$eq": owner_id}})

    # -- adapters ----------------------------------------------------------
    def query(self, question: str, *, k: Optional[int] = None, sources=None,
              owner_id: str = "", notebook_id: str = "") -> List[dict]:
        return self.search(owner_id, notebook_id, question, k=k, source_ids=sources)

    def delete_by_source(self, owner_id, notebook_id, source_id):
        return self.delete_source(owner_id, notebook_id, source_id)

    def delete_by_notebook(self, owner_id, notebook_id):
        return self.delete_notebook(owner_id, notebook_id)

    def delete_by_owner(self, owner_id):
        return self.delete_all_for_owner(owner_id)


def make_store():
    """Return the Pinecone store when a key is set, else the in-memory store."""
    if config.PINECONE_API_KEY:
        try:
            return PineconeStore()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Pinecone unavailable (%s); using in-memory store.", e)
    return MemoryVectorStore()
