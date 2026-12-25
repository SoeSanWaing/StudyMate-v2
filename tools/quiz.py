"""Generate quiz questions from retrieved slide passages (seq2seq generation).

Produces N multiple-choice questions grounded in the slides, each with 4
options, the correct answer, a short explanation, and a citation. Output is
parsed into structured ``QuizQuestion`` objects so the UI can render
interactive cards.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from rag.retriever import format_context, gate_passages, retrieve

_SYSTEM = (
    "You are StudyMate, a quiz generator. Using ONLY the provided source "
    "excerpts, write multiple-choice questions to help a student revise. "
    "Every question MUST be answerable from the excerpts; do not invent facts "
    "or use outside knowledge. "
    "Return STRICT JSON: a list of objects with keys "
    '"question", "options" (array of 4 strings), "answer_index" (0-3), '
    '"explanation" (one sentence), "citation" (source name and page, '
    'e.g. "Notes.pdf p.5"). '
    "Return ONLY the JSON array, no prose."
)


@dataclass
class QuizQuestion:
    question: str
    options: List[str]
    answer_index: int
    explanation: str
    citation: str


def _parse_quiz(text: str) -> List[QuizQuestion]:
    """Extract the JSON array from the model output and validate each item."""
    if not text:
        return []
    # Grab the first [...] block to tolerate stray prose.
    m = re.search(r"\[.*\]", text, re.DOTALL)
    raw = m.group(0) if m else text
    try:
        data = json.loads(raw)
    except Exception:
        return []
    out: List[QuizQuestion] = []
    for item in data if isinstance(data, list) else []:
        try:
            opts = [str(o) for o in item["options"]][:4]
            if len(opts) != 4:
                continue
            idx = int(item.get("answer_index", 0))
            idx = max(0, min(3, idx))
            out.append(QuizQuestion(
                question=str(item["question"]).strip(),
                options=opts,
                answer_index=idx,
                explanation=str(item.get("explanation", "")).strip(),
                citation=str(item.get("citation", "")).strip(),
            ))
        except Exception:
            continue
    return out

def _topic_matches_passages(topic: str, passages: list) -> bool:
    """True if at least one non-trivial keyword from topic appears in passages."""
    if not topic or not topic.strip():
        return True
    stop = {"the", "and", "for", "with", "what", "how", "why", "from", "into", "about"}
    words = [
        w for w in re.findall(r"[a-zA-Z0-9]+", topic.lower())
        if len(w) >= 3 and w not in stop
    ]
    if not words:
        return True
    haystack = " ".join(
        (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")).lower()
        for p in passages
    )
    return any(w in haystack for w in words)

def generate_quiz(store, topic: str, *, n: int = 5, client=None,
                  k: Optional[int] = None, sources: Optional[list] = None,
                  owner_id: Optional[str] = None,
                  notebook_id: Optional[str] = None) -> dict:
    """Return {'questions': [QuizQuestion], 'citations': [str], 'used_fallback': bool}."""
    passages_raw = retrieve(store, topic, k=k, sources=sources,
                            owner_id=owner_id, notebook_id=notebook_id)
    # Apply relevance gate so off-topic passages never reach the model.
    passages = gate_passages(passages_raw)
    citations = [p.citation() for p in passages]

    if not passages or (topic.strip() and not _topic_matches_passages(topic, passages)):
        not_enough = (f"There is not enough material on \"{topic}\" in the "
                      "selected sources.")
        return {"questions": [], "citations": [], "used_fallback": False,
                "note": not_enough}

    if client is None or not getattr(client, "available", lambda: False)():
        return {"questions": [], "citations": citations,
                "used_fallback": True,
                "note": "Quiz generation needs an available model."}

    context = format_context(passages)
    user = (
        f"Topic: {topic}\nNumber of questions: {n}\n\n"
        f"Slide excerpts:\n{context}\n\nReturn the JSON array now."
    )
    try:
        text = client.chat(_SYSTEM, user, max_tokens=1200)
    except Exception:
        return {"questions": [], "citations": citations, "used_fallback": True}

    questions = _parse_quiz(text)[:n]
    return {"questions": questions, "citations": citations,
            "used_fallback": False}
