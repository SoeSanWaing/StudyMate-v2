"""Build suggestion chips and example topics from the user's OWN documents.

Nothing here is hardcoded to any course. Topics are derived from a document's
text (extracted once at ingest, then cached with the document record) and turned
into varied prompts.

Two pure, offline-testable pieces:
- ``suggest_prompts(topics, limit)`` — templated prompts from topics.
- ``extract_topics_fallback(lines, limit)`` — model-free topic extraction from
  slide titles / first lines, dropping generic boilerplate and duplicates.

An optional ``extract_topics_llm(...)`` makes ONE chat call per document at
ingest; callers fall back to ``extract_topics_fallback`` on any failure.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

# Prompt templates. Kept varied so chips don't all read the same way.
_TEMPLATES = ("What is {}?", "Summarize {}", "Quiz me on {}", "Explain {}")

# Generic slide words that make poor topics (lowercased, exact-ish match).
_GENERIC = {
    "agenda", "thank you", "thanks", "references", "reference", "outline",
    "introduction", "intro", "overview", "summary", "contents", "table of contents",
    "objectives", "learning objectives", "recap", "questions", "q&a", "q & a",
    "conclusion", "conclusions", "welcome", "disclaimer", "acknowledgements",
    "acknowledgments", "appendix", "end", "the end", "lesson", "module", "week",
}

# Document-metadata / classification boilerplate to skip when sampling text and
# to reject as topics (substring match, case-insensitive).
_BOILERPLATE = (
    "official", "classification", "sensitive", "confidential", "restricted",
    "document status", "version", "copyright", "page", "author", "date",
    "table of contents", "agenda", "thank you", "references",
)

# Words too common to count as a topic's "significant" word.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "be", "by", "as", "at", "from", "its", "this", "that", "these", "an",
    "introduction", "overview", "basics", "concepts", "study", "topic", "topics",
}

MAX_TOPICS = 6


def _is_boilerplate(line: str) -> bool:
    low = (line or "").lower()
    return any(b in low for b in _BOILERPLATE)


def _significant_words(topic: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", (topic or "").lower())
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


def filter_topics_in_text(topics: List[str], text: str,
                          limit: int = MAX_TOPICS) -> List[str]:
    """Keep only topics whose significant words actually appear in ``text``.

    Also drops boilerplate/metadata topics. Case-insensitive. Preserves order,
    de-dupes, caps at ``limit``. This is what stops the model inventing labels
    or returning document metadata as a "topic".
    """
    body = (text or "").lower()
    out: List[str] = []
    seen = set()
    for t in topics or []:
        t = _clean_topic(t)
        if not t or _is_generic(t) or _is_boilerplate(t):
            continue
        sig = _significant_words(t)
        if not sig:
            continue
        # Every significant word must be present in the document text.
        if not all(w in body for w in sig):
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= limit:
            break
    return out


def _clean_topic(s: str) -> str:
    """Normalise a candidate topic line into a short title."""
    s = (s or "").strip()
    # Drop leading list markers / numbering like "1.", "-", "•", "1)".
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s)
    # Collapse whitespace.
    s = re.sub(r"\s+", " ", s).strip(" .:-—–")
    return s


def _is_generic(s: str) -> bool:
    low = s.lower().strip()
    if not low:
        return True
    if low in _GENERIC:
        return True
    if _is_boilerplate(low):
        return True
    # A lone generic word (e.g. "Agenda") or very short tokens.
    return len(low) < 3


def extract_topics_fallback(lines: List[str], limit: int = MAX_TOPICS) -> List[str]:
    """Model-free topics from slide titles / first lines.

    Drops generic boilerplate and duplicates (case-insensitive), preserves first
    occurrence order, caps at ``limit``.
    """
    out: List[str] = []
    seen = set()
    for raw in lines or []:
        t = _clean_topic(raw)
        if not t or _is_generic(t):
            continue
        # Keep titles reasonably short (a topic, not a sentence).
        if len(t) > 60:
            t = t[:60].rsplit(" ", 1)[0]
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= limit:
            break
    return out


def parse_topics_json(text: str, limit: int = MAX_TOPICS) -> List[str]:
    """Parse a model reply expected to be a JSON array of topic strings.

    Tolerant: finds the first [...] block, ignores non-strings, cleans + dedupes.
    Returns [] if nothing usable.
    """
    if not text:
        return []
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    cand = [str(x) for x in arr if isinstance(x, (str, int, float))]
    return extract_topics_fallback(cand, limit=limit)


def extract_topics_llm(sample_text: str, *, client=None,
                       limit: int = MAX_TOPICS) -> List[str]:
    """ONE chat call to name up to ``limit`` topics from a small text sample.

    Returns [] on any problem (caller then uses the fallback). The rate limiter
    lives inside ``client.chat``.
    """
    if client is None or not getattr(client, "available", lambda: False)():
        return []
    system = (
        "You list the main SUBJECT topics a student would study from this "
        f"material. Reply with ONLY a JSON array of up to {limit} short topic "
        "names (2-4 words each), no prose. Only use topics that actually appear "
        "in the text. Do NOT include document labels, classification markings, "
        "versions, authors, dates, page headers, or anything not present in the "
        "text."
    )
    user = f"Material:\n{sample_text[:1500]}\n\nSubject topics as a JSON array:"
    try:
        reply = client.chat(system, user, max_tokens=200)
    except Exception:
        return []
    return parse_topics_json(reply, limit=limit)


def suggest_prompts(topics: List[str], limit: int = 4) -> List[str]:
    """Build up to ``limit`` varied prompts from topics.

    Uses a different template and a different topic for each prompt where
    possible (cycling templates, walking topics). Returns [] if no topics.
    """
    topics = [t for t in (topics or []) if t and t.strip()]
    if not topics:
        return []
    prompts: List[str] = []
    seen = set()
    n = len(topics)
    i = 0
    # Walk topics; cycle templates so prompts stay varied.
    while len(prompts) < limit and i < n * len(_TEMPLATES):
        topic = topics[i % n]
        template = _TEMPLATES[i % len(_TEMPLATES)]
        p = template.format(topic)
        if p not in seen:
            seen.add(p)
            prompts.append(p)
        i += 1
    return prompts[:limit]


def topics_for_sample(sample_text: str, title_lines: List[str], *,
                      client=None, limit: int = MAX_TOPICS,
                      full_text: Optional[str] = None) -> List[str]:
    """Extract topics once at ingest: model first, then verify + fall back.

    - ``sample_text``: a snippet of BODY text (not just the first page).
    - ``title_lines``: model-free fallback source (slide titles / first lines).
    - ``full_text``: the document's text used to verify topics really occur in
      it (defaults to ``sample_text``). Model topics are kept only if their
      significant words appear in this text; if fewer than 2 survive, we use the
      no-model fallback instead.
    """
    verify_text = full_text if full_text is not None else sample_text
    model_topics = extract_topics_llm(sample_text, client=client, limit=limit)
    kept = filter_topics_in_text(model_topics, verify_text, limit=limit)
    if len(kept) >= 2:
        return kept
    # Fallback: model-free titles, also filtered to real, non-boilerplate topics.
    fb = extract_topics_fallback(
        [ln for ln in title_lines if not _is_boilerplate(ln)], limit=limit)
    return filter_topics_in_text(fb, verify_text, limit=limit) or fb
