"""Wire the real tool handlers into a Router (used by the Streamlit app)."""

from __future__ import annotations

from graph.router import Handlers, Router
from rag.answer import answer_question, renumber_citations


def _fmt_page(value) -> str:
    """Format a page number as a plain integer string ('35', never '35.0')."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value) if value else "?"
from tools.quiz import generate_quiz
from tools.summarize import summarize_topic
from tools.translate import translate_to_chinese
from vision.notes import check_notes


def make_router(store, client, *, last_answer_getter=None, sources_getter=None,
                owner_getter=None, notebook_getter=None,
                history_getter=None) -> Router:
    """Create a Router bound to the given vector store and NVIDIA client.

    Args:
        store: the vector store (store.py) for retrieval.
        client: NvidiaClient (may be unavailable -> tools fall back).
        last_answer_getter: optional callable returning the most recent answer
            text, so a bare "translate that" translates the last answer.
        sources_getter: optional callable returning the list of source IDs to
            scope retrieval to (None/[] = every source in the notebook).
        owner_getter/notebook_getter: callables returning the server-derived
            owner_id / notebook_id; forwarded so retrieval is ALWAYS scoped.
    """

    def _scope():
        return sources_getter() if sources_getter is not None else None

    def _owner():
        return owner_getter() if owner_getter is not None else None

    def _nb():
        return notebook_getter() if notebook_getter is not None else None

    def _answer(text):
        hist = history_getter() if history_getter is not None else None
        res = answer_question(store, text, client=client, sources=_scope(),
                             owner_id=_owner(), notebook_id=_nb(),
                             history=hist)
        answer_text, reordered = renumber_citations(
            res.answer, res.cited_sources())
        return {"kind": "answer", "answer": answer_text,
                "citations": [f"[{c['rank']}] p.{_fmt_page(c.get('page'))} · {c.get('source_file','?')}"
                              for c in reordered],
                "cited_sources": reordered,
                "used_fallback": res.used_fallback}

    def _summarize(text):
        out = summarize_topic(store, text, client=client, sources=_scope(),
                             owner_id=_owner(), notebook_id=_nb())
        out["kind"] = "summary"
        return out

    def _quiz(text):
        out = generate_quiz(store, text, client=client, sources=_scope(),
                           owner_id=_owner(), notebook_id=_nb())
        out["kind"] = "quiz"
        return out

    def _translate(text):
        # If the user didn't give text to translate, use the last answer.
        payload = text
        if last_answer_getter is not None and len(text.split()) <= 3:
            payload = last_answer_getter() or text
        out = translate_to_chinese(payload, client=client)
        out["kind"] = "translation"
        return out

    def _image(image_bytes):
        out = check_notes(image_bytes, store=store, client=client, sources=_scope(),
                         owner_id=_owner(), notebook_id=_nb())
        out["kind"] = "notes_check"
        return out

    handlers = Handlers(answer=_answer, summarize=_summarize, quiz=_quiz,
                        translate=_translate, image=_image)
    return Router(handlers, client=client)
