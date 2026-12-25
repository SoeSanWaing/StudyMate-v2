"""Retrieval helpers: turn a question into ranked slide passages.

Thin layer over ``VectorStore.query`` that also formats the retrieved passages
into a numbered context block the LLM can read, and a parallel list of
citations the UI can display. Keeping these together guarantees the answer and
its citations refer to the same passages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import config


@dataclass
class Passage:
    """One retrieved slide passage with its citation fields."""

    rank: int            # 1-based position in the results
    text: str
    source_file: str
    page: int
    distance: float
    source_id: str = ""  # which source this came from (for the citation viewer)

    def citation(self) -> str:
        return f"{self.source_file} p.{self.page}"

    def as_dict(self) -> dict:
        """Structured citation for a clickable viewer (C3)."""
        return {"source_id": self.source_id, "source_file": self.source_file,
                "page": self.page, "text": self.text, "rank": self.rank}

    @property
    def relevance(self) -> float:
        """0..1 relevance score (1 = closest). Cosine: relevance = 1 - distance.

        Clamped to [0, 1] so a noisy backend can't push it out of range.
        """
        return max(0.0, min(1.0, 1.0 - float(self.distance)))


def retrieve(store, question: str, k: Optional[int] = None,
             sources: Optional[List[str]] = None,
             *, owner_id: Optional[str] = None,
             notebook_id: Optional[str] = None) -> List[Passage]:
    """Return ranked Passages for a question (empty list if nothing indexed).

    ``sources`` optionally scopes retrieval to specific document names.
    ``owner_id`` / ``notebook_id`` are forwarded to the store when it supports
    them (Stage 3 Pinecone isolation); stores that don't accept them still work.
    """
    k = config.TOP_K if k is None else k
    raw = _store_query(store, question, k=k, sources=sources,
                       owner_id=owner_id, notebook_id=notebook_id)
    passages: List[Passage] = []
    for i, r in enumerate(raw, start=1):
        passages.append(
            Passage(
                rank=i,
                text=r.get("text", ""),
                source_file=str(r.get("source_file", "?")),
                page=r.get("page", "?"),
                distance=float(r.get("distance", 0.0)),
                source_id=str(r.get("source_id", "")),
            )
        )
    return passages


def _store_query(store, question, *, k, sources, owner_id, notebook_id):
    """Call store.query, passing owner/notebook only if the store accepts them.

    Keeps v1 stores (query(text, k, sources)) working while letting the Stage 3
    store enforce owner_id/notebook_id filtering without changing callers.
    """
    try:
        return store.query(question, k=k, sources=sources,
                           owner_id=owner_id, notebook_id=notebook_id)
    except TypeError:
        return store.query(question, k=k, sources=sources)


def gate_passages(passages: List[Passage],
                  threshold: Optional[float] = None) -> List[Passage]:
    """Drop passages weaker than the relevance threshold (the relevance gate).

    Applied BEFORE generation so weak/irrelevant matches never reach the answer
    or the notes checker. Order is preserved. ``threshold`` defaults to
    ``config.RELEVANCE_THRESHOLD``.
    """
    thr = config.RELEVANCE_THRESHOLD if threshold is None else threshold
    return [p for p in passages if p.relevance >= thr]


def format_context(passages: List[Passage]) -> str:
    """Build a numbered context block for the prompt, each tagged with its source."""
    blocks = []
    for p in passages:
        blocks.append(f"[{p.rank}] ({p.citation()})\n{p.text}")
    return "\n\n".join(blocks)
