"""Tests for document-driven suggestion prompts (no hardcoded topics)."""

from ingest.topics import LocalTopicsCache
from rag.suggestions import (
    extract_topics_fallback,
    filter_topics_in_text,
    suggest_prompts,
)


def test_filter_topics_keeps_only_in_text_and_drops_metadata():
    text = ("Gradient descent updates weights using the learning rate. "
            "Backpropagation computes gradients layer by layer.")
    topics = [
        "Gradient Descent",     # words appear in text -> kept
        "Backpropagation",      # appears -> kept
        "Official Sensitive",   # classification boilerplate -> dropped
        "Version 2.1",          # metadata -> dropped
        "Quantum Entanglement",  # invented, not in text -> dropped
    ]
    kept = filter_topics_in_text(topics, text)
    assert kept == ["Gradient Descent", "Backpropagation"]


def test_empty_topics_gives_no_prompts():
    # No documents / no topics => no chips at all.
    assert suggest_prompts([]) == []
    assert suggest_prompts(None) == []
    assert suggest_prompts(["   "]) == []


def test_fallback_drops_generic_titles_and_duplicates():
    lines = [
        "Agenda",                  # generic -> dropped
        "Introduction",            # generic -> dropped
        "Neural Networks",         # kept
        "1. Neural Networks",      # duplicate (after cleaning) -> dropped
        "Backpropagation",         # kept
        "Thank you",               # generic -> dropped
        "References",              # generic -> dropped
    ]
    topics = extract_topics_fallback(lines)
    assert topics == ["Neural Networks", "Backpropagation"]


def test_prompts_only_use_selected_document_topics(tmp_path):
    # Two documents with different topics; selecting one must only yield that
    # document's topics in the prompts.
    cache = LocalTopicsCache(path=str(tmp_path / "_topics.json"))
    cache.set("A.pdf", ["Photosynthesis", "Chloroplasts"])
    cache.set("B.pdf", ["French Revolution", "Napoleon"])

    selected = ["A.pdf"]
    topics = cache.topics_for(selected)
    prompts = suggest_prompts(topics, limit=4)

    assert prompts  # non-empty
    joined = " | ".join(prompts)
    assert "Photosynthesis" in joined or "Chloroplasts" in joined
    # None of B's topics may leak in.
    assert "French Revolution" not in joined
    assert "Napoleon" not in joined
