"""Compose a grounded, cited answer from retrieved slide passages.

The LLM is instructed to answer ONLY from the provided slide context and to
cite the passages it used by their [n] markers. If the context doesn't contain
the answer, it must say so rather than inventing one — this is the guard that
keeps a study tool trustworthy.

If no NVIDIA client is available, a rule-based fallback returns the top passages
verbatim with their citations, so the app still gives a grounded (if unpolished)
response offline.
"""

from __future__ import annotations

import config
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from rag.retriever import Passage, format_context, gate_passages, retrieve

logger = logging.getLogger("studymate")

# Follow-up signal words — if the question is short AND contains one of these,
# rewrite it into a standalone query before retrieval.
_FOLLOWUP_WORDS = frozenset([
    "it", "that", "this", "them", "those", "first", "second", "third",
    "last", "previous", "next", "more", "again", "why", "how", "which",
    "what", "who", "when", "where",
])


def _is_followup(question: str) -> bool:
    """True when the question looks like it references a previous turn."""
    words = re.findall(r"\w+", question.lower())
    return len(words) <= 15 and bool(_FOLLOWUP_WORDS & set(words))


def _build_history_context(history: list, n: int) -> str:
    """Build a short history block from the last n turns for the model."""
    if not history or n <= 0:
        return ""
    # history items: {role, content}
    turns = history[-n:]
    lines = []
    for m in turns:
        role = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {(m.get('content') or '')[:400]}")
    return "\n".join(lines)


_REWRITE_SYSTEM = (
    "Given the conversation history and the new question, rewrite the new "
    "question as a fully self-contained question that includes all the context "
    "needed to understand it, in one sentence. Output ONLY the rewritten "
    "question, nothing else."
)


def rewrite_query(question: str, history: list, *, client=None) -> str:
    """Rewrite a follow-up question into a standalone query. Returns original on failure."""
    if not history or client is None:
        return question
    if not getattr(client, "available", lambda: False)():
        return question
    hist = _build_history_context(history, config.CHAT_HISTORY_TURNS)
    user = f"Conversation:\n{hist}\n\nNew question: {question}"
    try:
        rewritten = (client.chat(_REWRITE_SYSTEM, user, max_tokens=120) or "").strip()
        if rewritten:
            logger.info("Query rewritten: %r -> %r", question, rewritten)
            return rewritten
    except Exception:
        pass
    return question


# Exact sentence the model must use when nothing covers the question. Detecting
# it lets the UI show NO sources (PRD C2/C4).
NOT_COVERED = "This isn't covered in your sources."

_SYSTEM = (
    "You are StudyMate, a study assistant for students. Answer the question "
    "USING ONLY the provided source excerpts. Rules:\n"
    f"- If the excerpts do not contain the answer, reply EXACTLY: '{NOT_COVERED}' "
    "and nothing else. Do not use outside knowledge or invent facts.\n"
    "- If the excerpts cover only PART of the question, answer the covered part "
    "and then add a line starting 'Not in your sources:' naming what is missing.\n"
    "- Excerpts may come from DIFFERENT modules or files. Use ONLY the excerpts "
    "actually relevant to the question's subject, and do NOT merge facts from "
    "unrelated modules. If excerpts describe different modules, prefer the ones "
    "matching the question and ignore the rest — never blend two modules.\n"
    "- Be clear and concise, suitable for a student revising.\n"
    "- Cite the excerpts you used with their bracket numbers, e.g. [1], [2].\n"
    "- Prefer the students' own wording where helpful.\n"
    "- Be warm, encouraging, and clear—like a helpful study buddy—while staying concise.\n"
)


_CITE_MARKER_RE = re.compile(r"\[(\d+)\]")


def _is_not_covered(text: str) -> bool:
    """True if the answer text signals the question isn't covered."""
    t = (text or "").strip().lower()
    return (not t) or t.startswith("this isn't covered") or t.startswith(
        "this is not covered")


@dataclass
class RAGAnswer:
    """A grounded answer plus the passages/citations behind it."""

    answer: str
    passages: List[Passage] = field(default_factory=list)
    used_fallback: bool = False

    def all_citations(self) -> List[str]:
        """Every retrieved passage's citation (the full candidate list)."""
        return [p.citation() for p in self.passages]

    def cited_ranks(self) -> List[int]:
        """The [n] markers the answer actually referenced, in order, de-duped."""
        seen = []
        for m in _CITE_MARKER_RE.findall(self.answer or ""):
            r = int(m)
            if r not in seen:
                seen.append(r)
        return seen

    def used_passages(self) -> List[Passage]:
        """Only the passages the answer actually cited with [n].

        Stage 1 rule (PRD C4): NO fallback to the top 1-2 passages. If the
        answer is "not covered", or cited nothing, we return an EMPTY list so
        the UI shows no sources. This is the fix for "still lists sources after
        not covered".
        """
        if _is_not_covered(self.answer):
            return []
        ranks = self.cited_ranks()
        if not ranks:
            return []
        by_rank = {p.rank: p for p in self.passages}
        return [by_rank[r] for r in ranks if r in by_rank]

    def citations(self) -> List[str]:
        """Citations to DISPLAY: only the ones the answer used (may be empty)."""
        return [p.citation() for p in self.used_passages()]

    def cited_sources(self) -> List[dict]:
        """Structured citations (source_id/page/extract) for a clickable viewer."""
        return [p.as_dict() for p in self.used_passages()]

    def is_not_covered(self) -> bool:
        """True when the answer says the question isn't covered by the sources."""
        return _is_not_covered(self.answer)


def _fallback_answer(question: str, passages: List[Passage]) -> RAGAnswer:
    if not passages:
        return RAGAnswer(answer=NOT_COVERED, passages=[], used_fallback=True)
    lines = [
        "(Offline mode — showing the most relevant source excerpts.)",
        "",
    ]
    for p in passages:
        snippet = p.text.strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:300] + "…"
        lines.append(f"[{p.rank}] ({p.citation()}) {snippet}")
    return RAGAnswer(answer="\n".join(lines), passages=passages, used_fallback=True)


def answer_question(
    store,
    question: str,
    *,
    client=None,
    k: Optional[int] = None,
    sources: Optional[List[str]] = None,
    owner_id: Optional[str] = None,
    notebook_id: Optional[str] = None,
    threshold: Optional[float] = None,
    history: Optional[list] = None,
    language: str = "English",
) -> RAGAnswer:
    """Retrieve, gate weak matches, then produce a grounded cited answer.

    ``history`` is the recent chat turns used for context and follow-up rewriting.
    ``language`` controls the output language when the question is covered.
    """
    # Rewrite follow-up questions into standalone queries for retrieval.
    retrieval_question = question
    if config.CHAT_FOLLOWUP_REWRITE and history and _is_followup(question):
        retrieval_question = rewrite_query(question, history, client=client)

    passages = retrieve(store, retrieval_question, k=k, sources=sources,
                        owner_id=owner_id, notebook_id=notebook_id)
    passages = gate_passages(passages, threshold)

    if not passages:
        return RAGAnswer(answer=NOT_COVERED, passages=[],
                         used_fallback=client is None)

    if client is None or not getattr(client, "available", lambda: False)():
        return _fallback_answer(question, passages)

    context = format_context(passages)
    hist_block = _build_history_context(history or [], config.CHAT_HISTORY_TURNS)
    conv_part = f"\nConversation so far:\n{hist_block}\n" if hist_block else ""
    user = (
        f"Source excerpts:\n{context}\n"
        f"{conv_part}\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts above, and cite with [n]."
    )

    system_prompt = _SYSTEM
    if language and language != "English":
        system_prompt += (
            f"\n- IMPORTANT: If the answer IS covered by the excerpts, write your "
            f"response in {language}. (If it is NOT covered, still reply EXACTLY: "
            f"'{NOT_COVERED}'.)\n"
        )

    try:
        text = client.chat(system_prompt, user)
    except Exception:
        return _fallback_answer(question, passages)

    return RAGAnswer(answer=text or "", passages=passages, used_fallback=False)


def renumber_citations(answer_text: str, cited: list) -> tuple:
    """Renumber [n] markers in the answer to be contiguous from [1].

    ``cited`` is the list of cited_sources dicts (rank, source_file, page, text).
    Returns (renumbered_text, reordered_cited_sources).
    """
    if not cited or not answer_text:
        return answer_text, cited
    # Find old ranks in order of first appearance.
    old_ranks = []
    seen = set()
    for m in re.finditer(r"\[(\d+)\]", answer_text):
        r = int(m.group(1))
        if r not in seen:
            old_ranks.append(r)
            seen.add(r)
    if not old_ranks:
        return answer_text, cited
    # Build mapping old_rank → new_rank (1-based, in appearance order).
    rank_map = {old: new for new, old in enumerate(old_ranks, start=1)}
    # Reorder cited_sources to match.
    by_rank = {c.get("rank", i + 1): c for i, c in enumerate(cited)}
    reordered = []
    for old in old_ranks:
        c = by_rank.get(old)
        if c:
            reordered.append({**c, "rank": rank_map[old]})
    # Replace in text.
    new_text = re.sub(r"\[(\d+)\]",
                      lambda m: f"[{rank_map.get(int(m.group(1)), int(m.group(1)))}]",
                      answer_text)
    return new_text, reordered