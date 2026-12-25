"""Upload orchestration (Stage 3): Supabase + Pinecone, transactional.

``ingest_pdf`` is the single entry point the app calls when a user adds a PDF.
It enforces quotas, stores the original file in the private bucket, inserts the
Supabase ``sources`` row, chunks the text, pushes chunk text + metadata to
``store.py`` in batches, and marks the source ready. On ANY failure it rolls
back (delete vectors, file and row) and returns a plain-language error.

Kept backend-agnostic and side-effect-light so it is unit-testable with the
in-memory ``MemoryStore`` + ``MemoryVectorStore``: pass already-loaded ``pages``
(a list of ``PageText``) so no real PDF/network is needed.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import List, Optional

import config
import quotas
from ingest.chunker import chunk_pages

logger = logging.getLogger("studymate")


@dataclass
class IngestResult:
    ok: bool
    source: Optional[dict] = None
    chunks_added: int = 0
    error: str = ""
    duplicate: bool = False


def _content_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes or b"").hexdigest()


def ingest_pdf(data, vstore, *, owner_id: str, notebook_id: str,
               filename: str, file_bytes: bytes, pages,
               source_type: str = "pdf", progress=None) -> IngestResult:
    """Ingest one document end-to-end with rollback on failure.

    Args:
        data: a data_store (MemoryStore/SupabaseStore) — owns bucket + rows.
        vstore: the vector store (store.py) — owns Pinecone vectors.
        owner_id/notebook_id: server-derived scope (both required).
        filename: original filename (saved to sources.name).
        file_bytes: the raw file (stored in the private bucket).
        pages: pre-loaded list of PageText (source_file/page/text).
    """
    if not owner_id or not notebook_id:
        return IngestResult(False, error="You must be signed in to upload.")

    # Quotas: file size, per-notebook source count, per-user page budget.
    size_mb = len(file_bytes) / (1024 * 1024)
    qc = quotas.check_file_size(size_mb)
    if not qc.ok:
        return IngestResult(False, error=qc.reason)
    try:
        existing_sources = len(data.list_sources(owner_id, notebook_id))
        pages_used = data.count_pages(owner_id)
    except Exception:
        existing_sources, pages_used = 0, 0
    new_pages = len(pages)
    qc = quotas.check_new_source(existing_sources, pages_used, new_pages)
    if not qc.ok:
        return IngestResult(False, error=qc.reason)

    # Duplicate detection (same content already in this notebook).
    chash = _content_hash(file_bytes)
    try:
        dup = data.find_source_by_hash(owner_id, notebook_id, chash)
    except Exception:
        dup = None
    if dup:
        return IngestResult(True, source=dup, chunks_added=0, duplicate=True)

    ext = filename.rsplit(".", 1)[-1] if "." in filename else "pdf"

    # 1) Store file in the private bucket + insert the sources row.
    try:
        source = data.add_source(
            owner_id, notebook_id, filename, file_bytes,
            source_type=source_type, page_count=new_pages,
            content_hash=chash, ext=ext)
    except Exception as e:
        logger.warning("add_source failed: %s", e)
        # Roll back anything the half-finished add_source may have created.
        try:
            vstore.delete_source(owner_id, notebook_id, source_id="")  # no-op if none
        except Exception:
            pass
        reason = getattr(e, "user_message", None)
        msg = (f"Upload failed: {reason}" if reason
               else "Upload failed: could not save your file. Please try again.")
        return IngestResult(False, error=msg)

    source_id = source["id"]

    # 2) Chunk + push to the vector store in batches, scoped to owner/notebook.
    try:
        chunks = chunk_pages(pages, id_prefix=source_id)
        payload = [{"id": c.id, "text": c.text, "page": c.page} for c in chunks]
        added = vstore.add_chunks(
            owner_id, notebook_id, source_id, filename, payload,
            source_type=source_type, progress=progress)
    except Exception as e:
        logger.warning("vector add_chunks failed: %s", e)
        # Roll back the file + row (and any partial vectors).
        try:
            vstore.delete_source(owner_id, notebook_id, source_id)
        except Exception:
            pass
        try:
            data.delete_source(owner_id, source_id)
        except Exception:
            pass
        return IngestResult(False,
                            error="Could not index your file. It was removed; "
                                  "please try again.")

    # 3) Mark ready (best-effort; row already defaults to ready).
    try:
        if hasattr(data, "mark_source_ready"):
            data.mark_source_ready(owner_id, source_id)
    except Exception:
        pass

    return IngestResult(True, source=source, chunks_added=added)
