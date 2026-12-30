"""StudyMate — AI Lecture Assistant (premium redesign, Streamlit).

A unified learning workspace:
- LEFT sidebar  : branding, New Chat, Chat History, Language, source library, upload.
- CENTER        : the AI study assistant — welcome screen with suggested
                  prompts, a clean conversation, and Perplexity-style citations
                  that show ONLY the sources the answer actually used.
- RIGHT panel   : collapsible study tools (Summary, Quiz, Translate, Notes Checker).

All backend logic is preserved: NVIDIA NIM via nvidia_client, Chroma retrieval,
the LangGraph router, and every study tool. This file is presentation only.

Run (project venv):
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
import auth
import quotas
from data_store import make_data_store
from graph.build import make_router
from ingest.loader import load_pdf
from ingest.pipeline import ingest_pdf


def format_sgt(iso_str: str) -> str:
    """Format an ISO-8601 UTC timestamp as 'DD Mon YYYY HH:MM SGT'.

    Uses zoneinfo (Python 3.9+). Falls back to a simple +8 h offset
    so the app works even without the tzdata package.
    """
    if not iso_str:
        return ""
    try:
        from datetime import datetime, timezone, timedelta
        from zoneinfo import ZoneInfo
        try:
            tz = ZoneInfo("Asia/Singapore")
        except Exception:
            tz = timezone(timedelta(hours=8))
        dt_str = iso_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str).astimezone(tz)
        return f"{dt.day} {dt.strftime('%b %Y %H:%M SGT')}"
    except Exception:
        # Last resort: strip the T and use first 16 chars
        return (iso_str or "").replace("T", " ")[:16] + " UTC"


from ingest.topics import LocalTopicsCache
from modes import friendly_error
from nvidia_client import NvidiaClient
from rag.suggestions import suggest_prompts, topics_for_sample
from store import clean_float_pages, make_store

st.set_page_config(page_title="StudyMate — AI Lecture Assistant",
                   page_icon="🎓", layout="wide",
                   initial_sidebar_state="auto")

# Merge over a complete default palette so a missing/old THEME key can never
# crash the CSS (defensive against a stale cached config module).
_THEME_DEFAULTS = {
    "primary": "#4f46e5", "primary_soft": "#eef2ff", "secondary": "#2563eb",
    "background": "#f8fafc", "surface": "#ffffff", "accent": "#6366f1",
    "success": "#10b981", "text": "#1e293b", "text_muted": "#64748b",
    "border": "#e2e8f0",
}
T = {**_THEME_DEFAULTS, **getattr(config, "THEME", {})}


# ===========================================================================
# Design system (injected once): Inter font + tokens + component styles.
# ===========================================================================
def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stMarkdown, .stButton, .stTextInput,
        .stTextArea, .stRadio, .stSelectbox, .stChatInput {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .block-container {{ padding-top: 2.6rem; padding-bottom: 1rem; max-width: 1500px; }}
        header[data-testid="stHeader"] {{ background: transparent; }}

        /* --- typographic scale --- */
        .sm-h1 {{ font-size: 1.55rem; font-weight: 800; color: {T['text']};
                  letter-spacing: -0.02em; margin: 0; }}
        .sm-h2 {{ font-size: 1.05rem; font-weight: 700; color: {T['text']}; margin: 0 0 2px; }}
        .sm-muted {{ color: {T['text_muted']}; font-size: 0.86rem; }}

        /* --- brand --- */
        .sm-brand {{ display:flex; align-items:center; gap:10px; margin-bottom:4px; }}
        .sm-logo {{ width:34px; height:34px; border-radius:9px;
                    background:linear-gradient(135deg,{T['primary']},{T['secondary']});
                    display:flex; align-items:center; justify-content:center;
                    color:white; font-size:1.1rem; font-weight:800; }}
        .sm-brand-name {{ font-weight:800; font-size:1.15rem; color:{T['text']};
                          letter-spacing:-0.02em; }}
        .sm-brand-tag {{ font-size:0.72rem; color:{T['text_muted']}; margin-top:-3px; }}

        /* --- source items --- */
        .sm-src {{ display:flex; align-items:center; gap:8px; padding:8px 10px;
                   border:1px solid {T['border']}; border-radius:10px;
                   background:{T['surface']}; margin-bottom:6px; font-size:0.84rem;
                   color:{T['text']}; }}
        .sm-src.active {{ border-color:{T['primary']}; background:{T['primary_soft']}; }}
        .sm-src .doc {{ font-size:1rem; }}

        /* --- status dots --- */
        .sm-status {{ display:flex; align-items:center; gap:7px; font-size:0.8rem;
                      color:{T['text_muted']}; padding:3px 0; }}
        .dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
        .dot.ok {{ background:{T['success']}; }}
        .dot.warn {{ background:#f59e0b; }}

        /* --- chips / citations --- */
        .sm-chip {{ display:inline-block; background:{T['primary_soft']};
                    color:{T['primary']}; border:1px solid #c7d2fe;
                    padding:3px 10px; border-radius:999px; font-size:0.76rem;
                    font-weight:600; margin:3px 5px 0 0; }}

        /* --- welcome hero --- */
        .sm-hero {{ text-align:center; padding:34px 10px 12px; }}
        .sm-hero .big {{ font-size:1.7rem; font-weight:800; color:{T['text']};
                         letter-spacing:-0.02em; }}
        .sm-hero .sub {{ color:{T['text_muted']}; margin-top:6px; font-size:0.95rem; }}

        /* --- cards --- */
        .sm-card {{ background:{T['surface']}; border:1px solid {T['border']};
                    border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(16,24,40,0.04); }}
        .sm-tool-head {{ font-weight:700; color:{T['text']}; font-size:0.98rem; }}
        .sm-tool-desc {{ color:{T['text_muted']}; font-size:0.82rem; margin-bottom:8px; }}

        /* --- buttons --- */
        .stButton > button {{ border-radius:10px; font-weight:600; border:1px solid {T['border']}; }}
        .stButton > button[kind="primary"] {{
            background:{T['primary']}; border-color:{T['primary']}; }}
        .stButton > button:hover {{ border-color:{T['primary']}; color:{T['primary']}; }}
        .stButton > button[kind="primary"]:hover {{ color:white; filter:brightness(1.05); }}

        /* chat input polish */
        .stChatInput textarea {{ border-radius:12px !important; }}

        /* Hide the "Press Enter to submit form" hint that overlaps placeholders
           (Streamlit 1.42+ renders it as InputInstructions). */
        [data-testid="InputInstructions"] {{ display:none !important; }}
        div[data-testid="stForm"] [data-testid="InputInstructions"] {{ display:none !important; }}

        /* --- Mobile / narrow-screen (phone) -------------------------------- */
        @media (max-width: 768px) {{
          /* Stack columns: chat and tools each take full width */
          [data-testid="column"] {{ min-width: 100% !important; flex: 1 1 100% !important; }}
          /* Use viewport-relative height for the chat history box */
          [data-testid="stVerticalBlockBorderWrapper"] {{
            max-width: 100vw !important; overflow-x: hidden !important; }}
          /* Height overrides for the two main scrollable panels */
          .st-key-chat_history {{ height: 60vh !important; }}
          .st-key-tools_panel {{ height: 70vh !important; }}
          /* Sidebar buttons fill width on mobile */
          section[data-testid="stSidebar"] button {{
            width: 100% !important; }}
          /* Prevent any element overflowing horizontally */
          .block-container, .main {{ overflow-x: hidden !important; max-width: 100vw !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# ===========================================================================
# Login gate (PRD 6.1). When OIDC is configured but the user isn't signed in,
# show the privacy notice + Google/Microsoft buttons and stop. Local dev with
# no [auth] secret skips the gate (single-user). Expired/missing login shows no
# data (A6): we stop before any store is read.
# ===========================================================================
def _login_screen() -> None:
    st.markdown("<div class='sm-hero'><div class='big'>🎓 StudyMate</div>"
                "<div class='sub'>Sign in to your private study workspace.</div>"
                "</div>", unsafe_allow_html=True)
    c = st.columns([1, 2, 1])[1]
    with c:
        st.info(auth.PRIVACY_NOTICE, icon="🔒")
        if st.button("Continue with Google", use_container_width=True, type="primary"):
            st.login("google")


if auth.auth_enabled() and not auth.is_logged_in():
    _login_screen()
    st.stop()

# owner_id comes from the verified server session (never user input). When auth
# is disabled for local dev, use a fixed local owner so data still namespaces.
OWNER_ID = auth.current_owner_id() or "local-dev-owner"


# ===========================================================================
# Cached resources + session state
# ===========================================================================
@st.cache_resource(show_spinner=False)
def get_client() -> NvidiaClient:
    return NvidiaClient()


@st.cache_resource(show_spinner=False)
def get_data_store(_vstore):
    # Single data-access layer; deletes vectors via the injected store.py.
    return make_data_store(vector_deleter=_vstore)


@st.cache_resource(show_spinner=False)
def get_topics_cache():
    # Per-document topics, extracted once at ingest (never on a normal rerun).
    return LocalTopicsCache()


@st.cache_resource(show_spinner=False)
def get_vstore():
    # The ONLY Pinecone handle in the app (store.py). In-memory when no key.
    return make_store()


client = get_client()
vstore = get_vstore()
topics_cache = get_topics_cache()
# data_store deletes vectors on cascade via the vector store (store.py).
data = get_data_store(vstore)

# Account setup (server-side): upsert the profile row ONLY. The default notebook
# is created LAZILY on first upload (see _ensure_notebook) so logging in never
# creates an empty notebook. Do NOT swallow failures here.
if not getattr(data, "available", lambda: True)():
    # Only when the Supabase URL or key is missing (offline/in-memory dev).
    st.warning("Account storage unavailable (Supabase not configured).")
    st.stop()
try:
    data.upsert_profile(OWNER_ID, auth.provider_name(getattr(st, "user", None)),
                        auth.current_email())
except Exception as e:
    reason = getattr(e, "user_message", None) or "please try again"
    st.error(f"Could not set up your account: {reason}")
    st.stop()


def _current_notebook_id():
    """The user's notebook id if one exists already, else None (no create)."""
    try:
        nbs = data.list_notebooks(OWNER_ID)
        return nbs[0]["id"] if nbs else None
    except Exception:
        return None


def _ensure_notebook():
    """Get-or-create the ACTIVE notebook (called only when uploading).

    If the user already has an active notebook selected, use it; otherwise
    get-or-create the default, select it, and return its id.
    """
    nb_id = st.session_state.get("active_nb")
    if nb_id:
        return nb_id
    nb = data.get_or_create_default_notebook(OWNER_ID)
    st.session_state.active_nb = nb["id"]
    return nb["id"]


def _load_chat_history(notebook_id, thread_id=None):
    """Load a notebook/thread's saved chat into session. [] if none/unavailable."""
    if not notebook_id:
        return []
    try:
        rows = data.list_messages(OWNER_ID, notebook_id, thread_id=thread_id)
    except Exception:
        return []
    return [{"role": m.get("role", "assistant"),
             "content": clean_float_pages(m.get("content", "")),
             "citations": [clean_float_pages(c) for c in (m.get("citations") or [])]}
            for m in rows]


st.session_state.setdefault("chat", [])            # [{role, content, citations}]
st.session_state.setdefault("active_thread", str(uuid.uuid4()))
st.session_state.setdefault("last_answer", "")
st.session_state.setdefault("quiz_questions", [])
st.session_state.setdefault("show_tools", True)
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("confirm_delete", None)
st.session_state.setdefault("scope_sources", [])
st.session_state.setdefault("notes_dialog_cit", None)
st.session_state.setdefault("language", "English")

# Active notebook: the one selected in session, else the user's first existing
# notebook, else None until the first upload lazily creates one.
if "active_nb" not in st.session_state:
    st.session_state.active_nb = _current_notebook_id()
NOTEBOOK_ID = st.session_state.active_nb

# Per-notebook chat history (N4): load once per notebook switch.
if st.session_state.get("_loaded_nb") != NOTEBOOK_ID:
    st.session_state.active_thread = str(uuid.uuid4())
    st.session_state.chat = []
    st.session_state.last_answer = ""
    st.session_state.scope_sources = []
    st.session_state.pop("view_citation", None)
    st.session_state.notes_dialog_cit = None
    st.session_state["_loaded_nb"] = NOTEBOOK_ID
    if NOTEBOOK_ID:
        try:
            data.touch_notebook(OWNER_ID, NOTEBOOK_ID)
        except Exception:
            pass

router = make_router(
    vstore, client,
    last_answer_getter=lambda: st.session_state.get("last_answer", ""),
    sources_getter=lambda: st.session_state.get("scope_sources") or None,
    owner_getter=lambda: OWNER_ID,
    notebook_getter=lambda: st.session_state.get("active_nb"),
    history_getter=lambda: st.session_state.get("chat", [])[:-1],
)


def _sources():
    """The user's documents for THIS notebook, from Supabase (not the index).

    Returns a list of dicts filtered by owner_id + notebook_id. Fields include
    id, name, source_type, page_count, created_at.
    """
    try:
        rows = data.list_sources(OWNER_ID, NOTEBOOK_ID)
        return [{"id": r["id"], "name": r.get("name", "?"),
                 "source_type": r.get("source_type", "pdf"),
                 "page_count": r.get("page_count") or 0,
                 "created_at": r.get("created_at", "")} for r in rows]
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def _source_pdf_bytes(owner_id, source_id):
    """Fetch a source's original PDF bytes from private storage (cached)."""
    try:
        row = data.get_source(owner_id, source_id)
        if not row or not row.get("file_path"):
            return None
        return data.get_file(owner_id, row["file_path"])
    except Exception:
        return None


def _render_preview(source_id):
    """Source preview (S3): page thumbnails + a single-page viewer."""
    import preview as pv

    row = data.get_source(OWNER_ID, source_id)
    name = row.get("name", "document") if row else "document"
    st.markdown(f"**Preview — {_pretty(name)}**")
    if not pv.available():
        st.caption("Page preview needs PyMuPDF (pip install pymupdf).")
        return
    pdf = _source_pdf_bytes(OWNER_ID, source_id)
    if not pdf:
        st.caption("Could not load this file for preview.")
        return
    n = pv.page_count(pdf)
    if n <= 0:
        st.caption("No pages to preview.")
        return
    page = st.number_input("Page", min_value=1, max_value=n, value=1,
                           step=1, key=f"pvpage_{source_id}")
    img = pv.render_page(pdf, int(page), zoom=1.6, source_id=source_id)
    if img:
        st.image(img, use_container_width=True, caption=f"Page {int(page)} of {n}")
    thumbs = pv.thumbnails(pdf, max_pages=6)
    if thumbs:
        st.caption("Pages")
        cols = st.columns(min(3, len(thumbs)))
        for i, t in enumerate(thumbs):
            cols[i % len(cols)].image(t, use_container_width=True)


def _page_int(value):
    """A 1-based int page, or None if not a usable page number."""
    try:
        n = int(float(value))
        return n if n >= 1 else None
    except (TypeError, ValueError):
        return None


def _fmt_page(value) -> str:
    """Format a page as a plain integer string ('35', never '35.0' or 'p.35.0')."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value) if value and str(value) != "?" else "?"


def _cite_label(c):
    """Chip label '[n] p.<page> · <file>' + full tooltip with extract."""
    rank = c.get("rank")
    pg = _page_int(c.get("page"))
    pstr = f"p.{pg}" if pg else "p.?"
    name = _pretty(c.get("source_file", "?"))
    short = name if len(name) <= 16 else name[:16] + "\u2026"
    rank_prefix = f"[{rank}] " if rank is not None else ""
    label = f"{rank_prefix}{pstr} \u00b7 {short}"
    extract = (c.get("text", "") or "")[:200]
    tip = f"{name} \u2014 {pstr}" + (f"\n{extract}" if extract else "")
    return label, tip


def _render_citation_viewer(cit):
    """Citation viewer (C3): open the cited page with the extract highlighted."""
    import preview as pv

    sid, extract = cit.get("source_id"), cit.get("text", "")
    page = _page_int(cit.get("page"))
    name = cit.get("source_file", "document")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{_pretty(name)} — p.{page if page else '?'}**")
        pdf = _source_pdf_bytes(OWNER_ID, sid) if sid else None
        img = (pv.render_page(pdf, page, zoom=1.8, highlight=extract, source_id=sid)
               if (pdf and pv.available() and page) else None)
        if img:
            st.image(img, use_container_width=True)
        elif not pv.available():
            st.caption("Page image needs PyMuPDF; showing the extract only.")
        else:
            st.caption("Could not render this page; showing the extract only.")
    with right:
        st.markdown("**Cited extract**")
        st.markdown(f"<div class='sm-card'>{(extract or '')[:1200]}</div>",
                    unsafe_allow_html=True)


def _name_for(source_id: str, srcs=None) -> str:
    srcs = srcs if srcs is not None else _sources()
    for s in srcs:
        if s["id"] == source_id:
            return s["name"]
    return "?"


def _pretty(name: str) -> str:
    """Human-friendly title from a filename."""
    base = name.rsplit(".", 1)[0]
    return base.replace("_", " ")


def _citations_html(cits) -> str:
    if not cits:
        return ""
    chips = "".join(f"<span class='sm-chip'>🔖 {c}</span>" for c in cits)
    return f"<div style='margin-top:8px'>{chips}</div>"


def _title_lines(pages) -> list:
    """First short line of each page — titles for the fallback topic extractor.

    Skips document/classification boilerplate so headers aren't offered as topics.
    """
    from rag.suggestions import _is_boilerplate

    lines = []
    for p in pages:
        first = next((ln.strip() for ln in (p.text or "").splitlines()
                      if ln.strip() and not _is_boilerplate(ln)), "")
        if first:
            lines.append(first)
    return lines


def _cache_topics_once(source_id: str, pages) -> None:
    """Extract + cache a document's topics once (model call, silent fallback).

    Keyed by source_id (stable; survives rename). The sample is taken from BODY
    pages (not just the first), and topics are verified against the document's
    own text so chips describe lesson content, not metadata.
    """
    if topics_cache.has(source_id):
        return
    titles = _title_lines(pages)
    # Sample body pages: skip the first (title/cover) page when there are more.
    body = pages[1:] if len(pages) > 1 else pages
    sample = "\n".join((p.text or "")[:400] for p in body[:8])
    full_text = "\n".join(p.text or "" for p in pages)
    try:
        topics = topics_for_sample(sample, titles, client=client,
                                   full_text=full_text)
    except Exception:
        topics = []
    topics_cache.set(source_id, topics)


def _scope_topics(selected_ids: list, all_ids: list) -> list:
    """Topics for the current selection ([] selection = all docs in scope)."""
    ids = selected_ids if selected_ids else list(all_ids)
    return topics_cache.topics_for(ids)


def _ensure_topics_for_scope(ids: list) -> list:
    """Return cached topics for `ids`; if empty (e.g., after a cloud restart),
    download the PDF bytes from Supabase once and extract + cache them."""
    topics = topics_cache.topics_for(ids)
    if topics or not ids:
        return topics

    for sid in ids[:2]:  # check up to 2 docs so initial load stays fast
        try:
            pdf_bytes = _source_pdf_bytes(OWNER_ID, sid)
            if not pdf_bytes:
                continue
            tmp_path = os.path.join(_ROOT, "uploads", f"_tmp_{sid}.pdf")
            os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
            with open(tmp_path, "wb") as f:
                f.write(pdf_bytes)
            try:
                pages = load_pdf(tmp_path)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            _cache_topics_once(sid, pages)
        except Exception:
            pass

    return topics_cache.topics_for(ids)


@st.dialog("Source page")
def _notes_citation_dialog():
    """Module-level dialog for notes citation viewer.

    Title is static ("Source page"); content is driven by notes_dialog_cit in
    session state. Must be defined at module level for Streamlit to register it
    correctly across reruns.
    """
    cit = st.session_state.get("notes_dialog_cit")
    if not cit:
        st.write("No citation selected.")
        return
    _render_citation_viewer(cit)
    if st.button("Close", key="ndlg_close", use_container_width=True):
        st.session_state.notes_dialog_cit = None
        st.rerun()


def _chat_to_markdown(messages: list, nb_name: str = "Chat") -> str:
    """Export chat history as a Markdown string with SGT timestamps."""
    from datetime import datetime, timezone, timedelta
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("Asia/Singapore")
    except Exception:
        tz = timezone(timedelta(hours=8))
    dt = datetime.now(tz)
    now = f"{dt.day} {dt.strftime('%b %Y %H:%M SGT')}"
    lines = [f"# {nb_name} — exported {now}\n"]
    for m in messages:
        role_label = "**You**" if m.get("role") == "user" else "**StudyMate**"
        lines.append(f"### {role_label}\n")
        lines.append((m.get("content") or "") + "\n")
        for c in (m.get("citations") or []):
            lines.append(f"> {c}")
        lines.append("")
    return "\n".join(lines)


# ===========================================================================
# SIDEBAR — Library & navigation
# ===========================================================================
with st.sidebar:
    st.markdown(
        "<div class='sm-brand'><div class='sm-logo'>🎓</div>"
        "<div><div class='sm-brand-name'>StudyMate</div>"
        "<div class='sm-brand-tag'>AI Lecture Assistant</div></div></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button("✦  New chat", use_container_width=True, type="primary"):
        st.session_state.active_thread = str(uuid.uuid4())
        st.session_state.chat = []
        st.session_state.last_answer = ""
        st.session_state.pop("view_citation", None)
        st.session_state.notes_dialog_cit = None
        st.rerun()

    # -- Chat History viewer (one entry per chat thread) -------------------
    # -- Chat History viewer (one entry per chat thread) -------------------
    with st.expander("🕘 Chat History", expanded=False):
        try:
            _threads = data.list_threads(OWNER_ID, NOTEBOOK_ID) if NOTEBOOK_ID else []
        except Exception:
            _threads = []
        if not _threads:
            st.caption("No saved chats in this notebook yet.")
        else:
            with st.container(height=260):
                for _t in _threads:
                    _tid = _t["thread_id"]
                    _raw = _t["title"].replace("\n", " ").strip()
                    _short = _raw if len(_raw) <= 28 else _raw[:28] + "…"
                    _cnt = _t["count"]
                    _is_cur = (_tid == st.session_state.get("active_thread"))
                    _label = f"{'▸ ' if _is_cur else '💬 '}{_short} ({_cnt})"
                    if st.button(_label, key=f"thread_{_tid}",
                                 use_container_width=True):
                        st.session_state.active_thread = _tid
                        st.session_state.chat = _load_chat_history(NOTEBOOK_ID, thread_id=_tid)
                        st.session_state.last_answer = ""
                        st.session_state.pop("view_citation", None)
                        st.session_state.notes_dialog_cit = None
                        st.rerun()

            _cur_tid = st.session_state.get("active_thread")
            _cur_thread = next((x for x in _threads if x["thread_id"] == _cur_tid), None)
            if _cur_thread:
                with st.form(f"rename_thread_form_{_cur_tid}", clear_on_submit=True):
                    _new_title = st.text_input(
                        "Rename current chat",
                        value="",
                        placeholder="New chat title…",
                        label_visibility="collapsed",
                    )
                    if st.form_submit_button("Rename current chat", use_container_width=True):
                        if _new_title.strip():
                            try:
                                data.rename_thread(OWNER_ID, NOTEBOOK_ID, _cur_tid, _new_title.strip())
                                st.toast("Chat renamed", icon="✏️")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Could not rename chat: {getattr(e, 'user_message', 'try again')}")
                        else:
                            st.error("Enter a title first.")

    # -- Language setting --------------------------------------------------
    _LANG_OPTIONS = [
        "English",
        "中文 (Chinese)",
        "Bahasa Melayu",
        "தமிழ் (Tamil)",
        "日本語 (Japanese)",
    ]
    st.session_state.language = st.selectbox(
        "🌐 Language",
        _LANG_OPTIONS,
        index=_LANG_OPTIONS.index(st.session_state.get("language", "English"))
        if st.session_state.get("language", "English") in _LANG_OPTIONS else 0,
        help="Sets the language for AI answers.",
    )

    # Download + Clear chat actions (scoped to current notebook).
    _chat_msgs = st.session_state.get("chat", [])
    if _chat_msgs:
        try:
            _all_nbs = data.list_notebooks(OWNER_ID)
            _nb_name_for_export = next(
                (n.get("name", "Chat") for n in _all_nbs
                 if n["id"] == st.session_state.get("active_nb")), "Chat")
        except Exception:
            _nb_name_for_export = "Chat"
        _dl_md = _chat_to_markdown(_chat_msgs, _nb_name_for_export)
        st.download_button(
            "⬇ Download chat", data=_dl_md.encode("utf-8"),
            file_name="studymate_chat.md", mime="text/markdown",
            use_container_width=True)
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state["_confirm_clear_chat"] = True
        if st.session_state.get("_confirm_clear_chat"):
            st.warning("Clear this notebook's chat history from the screen? "
                       "(Saved messages in Supabase are kept.)")
            _cc = st.columns(2)
            if _cc[0].button("Clear", key="clear_chat_yes", type="primary",
                             use_container_width=True):
                _nb_to_clear = st.session_state.get("active_nb")
                if _nb_to_clear:
                    try:
                        data.delete_messages(OWNER_ID, _nb_to_clear)
                    except Exception:
                        pass
                st.session_state.chat = []
                st.session_state.last_answer = ""
                st.session_state.pop("_confirm_clear_chat", None)
                st.rerun()
            if _cc[1].button("Cancel", key="clear_chat_no",
                             use_container_width=True):
                st.session_state.pop("_confirm_clear_chat", None)
                st.rerun()

    # -- Notebooks (N1/N2): pick, create, rename, delete -------------------
    st.markdown("<div class='sm-h2' style='margin-top:14px'>📓 Notebooks</div>",
                unsafe_allow_html=True)
    try:
        _nbs = data.list_notebooks(OWNER_ID)
    except Exception:
        _nbs = []
    if _nbs:
        _nb_ids = [n["id"] for n in _nbs]
        _cur = st.session_state.active_nb if st.session_state.active_nb in _nb_ids else _nb_ids[0]

        def _nb_label(nid):
            n = next((x for x in _nbs if x["id"] == nid), None)
            if not n:
                return "?"
            cnt = data.count_sources(OWNER_ID, nid) if hasattr(data, "count_sources") else 0
            noun = "doc" if cnt == 1 else "docs"
            return f"{n.get('name', 'Untitled')} · {cnt} {noun}"

        picked = st.selectbox("Notebook", options=_nb_ids, index=_nb_ids.index(_cur),
                              format_func=_nb_label, label_visibility="collapsed")
        # Show last-opened time as a caption (formatted SGT, not raw ISO).
        _picked_nb = next((x for x in _nbs if x["id"] == picked), {})
        _opened = _picked_nb.get("opened_at") or ""
        if _opened:
            st.caption(f"Last opened: {format_sgt(_opened)}")
        if picked != st.session_state.active_nb:
            st.session_state.active_nb = picked
            st.rerun()

        _cur_nb = next((x for x in _nbs if x["id"] == picked), {})
        st.session_state.setdefault("nb_rename_key", 0)
        with st.expander("Rename / delete this notebook",
                         expanded=not st.session_state.get("nb_edit_done", False)):
            with st.form(f"nb_rename_form_{picked}_{st.session_state.nb_rename_key}"):
                new_name = st.text_input(
                    "Name", value="",
                    placeholder="Notebook name",
                    key=f"nb_rename_{picked}_{st.session_state.nb_rename_key}")
                st.caption("Press Enter to save")
                save_name = st.form_submit_button("Save name", use_container_width=True)
            if save_name:
                if not new_name.strip():
                    st.error("Enter a new name.")
                else:
                    try:
                        data.rename_notebook(OWNER_ID, picked, new_name.strip())
                        st.toast("Name saved", icon="✏️")
                        st.session_state.nb_rename_key += 1
                        st.session_state.nb_edit_done = True
                    except Exception as e:
                        st.error(f"Could not rename: {getattr(e, 'user_message', 'try again')}")
                    st.rerun()
            if st.button("Delete", type="primary", use_container_width=True):
                st.session_state.confirm_delete_nb = picked
                st.rerun()

        _pend_nb = st.session_state.get("confirm_delete_nb")
        if _pend_nb and _pend_nb == picked:
            st.warning("Delete this notebook and ALL its sources, files, vectors "
                       "and chat history? This cannot be undone.")
            dc = st.columns(2)
            if dc[0].button("Delete everything", key="nb_del_yes",
                            type="primary", use_container_width=True):
                try:
                    data.delete_notebook(OWNER_ID, picked)
                finally:
                    st.session_state.confirm_delete_nb = None
                    st.session_state.active_nb = None
                    st.session_state.pop("_loaded_nb", None)
                st.rerun()
            if dc[1].button("Cancel", key="nb_del_no", use_container_width=True):
                st.session_state.confirm_delete_nb = None
                st.rerun()
    else:
        st.caption("No notebooks yet — upload a PDF to create your first one.")

    # Clear the one-shot "collapse after save" flag once consumed.
    if st.session_state.get("nb_edit_done"):
        st.session_state.nb_edit_done = False

    with st.expander("➕ New notebook"):
        with st.form("new_nb_form", clear_on_submit=True):
            nb_name = st.text_input("Notebook name", placeholder="Notebook name")
            st.caption("Press Enter to create")
            if st.form_submit_button("Create", use_container_width=True,
                                     type="primary") and nb_name.strip():
                qc = quotas.check_new_notebook(len(_nbs))
                if not qc.ok:
                    st.error(qc.reason)
                else:
                    try:
                        nb = data.create_notebook(OWNER_ID, nb_name.strip())
                        st.session_state.active_nb = nb["id"]
                        st.session_state.pop("_loaded_nb", None)
                        st.rerun()
                    except Exception as e:
                        st.error("Could not create notebook: "
                                 f"{getattr(e, 'user_message', 'try again')}")

    st.markdown("<div class='sm-h2' style='margin-top:14px'>📚 Your Library</div>",
                unsafe_allow_html=True)
    srcs = _sources()  # [{id, name, source_type, page_count, created_at}]
    # Sort newest first by created_at.
    srcs_sorted = sorted(srcs, key=lambda s: s.get("created_at") or "", reverse=True)
    query = st.text_input("Search materials", placeholder="Search materials…",
                          label_visibility="collapsed")
    shown = ([s for s in srcs_sorted if query.lower() in s["name"].lower()]
             if query else srcs_sorted)
    st.caption(f"{len(shown)} of {len(srcs)} documents")
    _preview_open = st.session_state.get("preview_source")

    with st.container(height=config.LIBRARY_HEIGHT):
        for s in shown:
            icon = "📝" if s.get("source_type") == "handwritten" else "📄"
            disp = _pretty(s["name"])
            pg_str = f"{s['page_count']} pages" if s.get("page_count") else ""
            added_str = format_sgt(s.get("created_at", "")) if s.get("created_at") else ""
            caption = " · ".join(filter(None, [pg_str, f"added {added_str}" if added_str else ""]))
            highlighted = _preview_open == s["id"]
            border_color = "#4f46e5" if highlighted else "#e2e8f0"
            st.markdown(
                f"<div style='padding:6px 8px;border:1px solid {border_color};"
                f"border-radius:8px;margin-bottom:4px;overflow-wrap:anywhere'>"
                f"<span>{icon} <b>{disp}</b></span>"
                + (f"<br/><small style='color:#64748b'>{caption}</small>" if caption else "")
                + "</div>",
                unsafe_allow_html=True,
            )
            btn_col1, btn_col2 = st.columns(2)
            if btn_col1.button("Preview", key=f"pv_{s['id']}", use_container_width=True):
                st.session_state.preview_source = (
                    None if _preview_open == s["id"] else s["id"])
                st.rerun()
            if btn_col2.button("Delete", key=f"del_{s['id']}", use_container_width=True):
                st.session_state.confirm_delete = s["id"]
                st.rerun()

    # Confirmation step before actually deleting a document.
    pending = st.session_state.get("confirm_delete")
    _pending_name = _name_for(pending, srcs) if pending else ""
    if pending and any(s["id"] == pending for s in srcs):
        st.warning(f"Remove “{_pretty(_pending_name)}” from your library? "
                   "Its file, text and vectors will be deleted.")
        cc = st.columns(2)
        if cc[0].button("Delete", key="confirm_del_yes",
                        type="primary", use_container_width=True):
            # data_store deletes the Supabase row + bucket file + vectors
            # (via the injected store.py) — all owner/notebook scoped.
            ok = data.delete_source(OWNER_ID, pending)
            topics_cache.delete(pending)
            st.session_state.confirm_delete = None
            st.toast(f"Removed {_pretty(_pending_name)}" if ok
                     else "Could not remove that document.", icon="\U0001f5d1\ufe0f")
            st.rerun()
        if cc[1].button("Cancel", key="confirm_del_no", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

    st.markdown("<div class='sm-h2' style='margin-top:12px'>⬆️ Add material</div>",
                unsafe_allow_html=True)
    # A counter in the key lets us RESET the uploader (clears the file name +
    # the Add button) by bumping it and rerunning.
    st.session_state.setdefault("uploader_key", 0)
    up = st.file_uploader("Upload a PDF", type=["pdf"],
                          key=f"uploader_{st.session_state.uploader_key}",
                          label_visibility="collapsed")
    if up is not None:
        if st.button(f"➕ Add “{up.name}” to library",
                     use_container_width=True, type="primary"):
            bar = st.progress(0.0, text=f"Reading {up.name}…")
            file_bytes = up.getvalue()
            nb_id = _ensure_notebook()  # lazy default notebook on first upload
            tmp = os.path.join(_ROOT, "uploads")
            os.makedirs(tmp, exist_ok=True)
            path = os.path.join(tmp, up.name)
            with open(path, "wb") as f:
                f.write(file_bytes)
            try:
                pages = load_pdf(path)
            finally:
                try:
                    os.remove(path)  # don't keep lesson content on disk
                except OSError:
                    pass
            bar.progress(0.25, text=f"Indexing {len(pages)} page(s)…")

            def _on_progress(done, total):
                frac = 0.25 + 0.7 * (done / max(1, total))
                bar.progress(min(0.95, frac),
                             text=f"Indexing… {done}/{total} batches")

            res = ingest_pdf(data, vstore, owner_id=OWNER_ID,
                             notebook_id=nb_id, filename=up.name,
                             file_bytes=file_bytes, pages=pages,
                             progress=_on_progress)
            bar.progress(1.0, text="Done")
            bar.empty()
            if not res.ok:
                st.error(res.error)  # keep the file selected so they can retry
            elif res.duplicate:
                st.info(f"“{up.name}” is already in your library.")
                st.session_state.uploader_key += 1  # reset the box
                st.rerun()
            else:
                _cache_topics_once(res.source["id"], pages)
                st.toast(f"Added {res.chunks_added} chunks from {up.name}", icon="✅")
                st.session_state.uploader_key += 1  # reset the box
                st.rerun()

    # Subtle status — small dots, not loud badges. Counts come from Supabase
    # (sources table), scoped to this owner + notebook — NOT the vector store.
    st.markdown("<div class='sm-h2' style='margin-top:14px'>Status</div>",
                unsafe_allow_html=True)
    ai_available = bool(getattr(client, "available", lambda: False)())
    ai_reason = "" if ai_available else getattr(client, "reason_unavailable",
                                                lambda: "unavailable")()
    doc_count = len(_sources())
    ai_dot = "ok" if ai_available else "warn"
    ai_txt = "AI online" if ai_available else f"Offline — {ai_reason}"
    vis_ok = ai_available and bool(config.VISION_MODEL)
    st.markdown(
        f"<div class='sm-status'><span class='dot {ai_dot}'></span>{ai_txt}</div>"
        f"<div class='sm-status'><span class='dot ok'></span>"
        f"{doc_count} documents in this notebook</div>"
        f"<div class='sm-status'><span class='dot {'ok' if vis_ok else 'warn'}'></span>"
        f"Vision {'ready' if vis_ok else 'unavailable'}</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.session_state.show_tools = st.toggle("Show study tools",
                                            value=st.session_state.show_tools)

    # Account (PRD 6.1 A4, 6.8 D2) + quota summary (N3).
    st.markdown("<div class='sm-h2' style='margin-top:14px'>👤 Account</div>",
                unsafe_allow_html=True)
    try:
        nb_count = len(data.list_notebooks(OWNER_ID))
        pages_used = data.count_pages(OWNER_ID)
        st.caption(quotas.summary_line(nb_count, pages_used))
    except Exception:
        st.caption("Account storage unavailable right now.")
    email = auth.current_email()
    if email:
        st.caption(f"Signed in as {email}")
    if auth.auth_enabled():
        if st.button("Sign out", use_container_width=True):
            st.logout()
        with st.expander("Delete my account"):
            st.caption("Permanently removes your notebooks, files, vectors, "
                       "chats and records. This cannot be undone.")
            if st.text_input("Type DELETE to confirm", key="del_acct") == "DELETE":
                if st.button("Delete everything", type="primary",
                             use_container_width=True):
                    try:
                        data.delete_account(OWNER_ID)
                        st.logout()
                    except Exception as e:
                        st.error(f"Could not delete account: {e}")


# ===========================================================================
# Shared render helpers
# ===========================================================================
def _save_message(role: str, content: str, citations=None) -> None:
    """Persist a chat message to the active notebook + thread. Best-effort."""
    nb = st.session_state.get("active_nb")
    if not nb:
        return
    tid = st.session_state.get("active_thread") or str(uuid.uuid4())
    st.session_state.active_thread = tid
    try:
        data.add_message(OWNER_ID, nb, role, content,
                         citations=citations or [], thread_id=tid)
    except Exception:
        pass


def _append(role: str, content: str, *, citations=None, cited_sources=None,
            persist=True) -> None:
    msg = {"role": role, "content": content, "citations": citations or []}
    if cited_sources:
        msg["cited_sources"] = cited_sources
    st.session_state.chat.append(msg)
    if persist:
        _save_message(role, content, citations)


def append_result(result: dict) -> None:
    """Append a router result to chat state + save it to the notebook."""
    kind = result.get("kind")
    if kind == "answer":
        text = result.get("answer", "")
        st.session_state.last_answer = text
        _append("assistant", text, citations=result.get("citations"),
                cited_sources=result.get("cited_sources"))
    elif kind == "summary":
        text = result.get("summary", "")
        st.session_state.last_answer = text
        _append("assistant", f"**Summary**\n\n{text}",
                citations=result.get("citations"))
    elif kind == "translation":
        text = result.get("translation", "")
        _append("assistant", f"**Translation**\n\n{text}")
    elif kind == "quiz":
        qs = result.get("questions", [])
        st.session_state.quiz_questions = qs
        _append("assistant",
                f"Generated **{len(qs)}** quiz questions — open the "
                f"**Quiz** tab to try them. →")
    elif kind == "notes_check":
        _append("assistant",
                "Upload a handwritten-notes image in the **Notes** tab. →")
    else:
        _append("assistant", str(result))


def process_prompt(prompt: str) -> None:
    """Run one turn and append the user + assistant messages to state."""
    _GREETING_RE = re.compile(
        r"^\s*(hi|hello|hey|yo|sup|good\s+(morning|afternoon|evening)|thanks|thank\s+you|thx)[!.,?\s]*$",
        re.IGNORECASE,
    )
    _append("user", prompt)
    if _GREETING_RE.match(prompt):
        low = prompt.strip().lower()
        if low.startswith(("thank", "thx")):
            reply = "You're welcome! Let me know if you want to explore anything else in your notes or try a quick quiz."
        else:
            reply = (
                "Hey there! 👋 I'm StudyMate, ready to help you revise. "
                "Ask me anything about your uploaded notes, or try **\"summarize …\"**, "
                "**\"quiz me on …\"**, or **\"translate …\"**."
            )
        _append("assistant", reply)
        return
    try:
        lang = st.session_state.get("language", "English")
        run_prompt = f"{prompt} (Answer in {lang}.)" if lang and lang != "English" else prompt
        with st.spinner("Searching your sources…"):
            out = router.run(run_prompt)
        append_result(out.get("result") or {})
    except Exception as e:
        print("CHAT ERROR:", repr(e))
        import traceback
        traceback.print_exc()
        _append("assistant", friendly_error(e), persist=False)


# ===========================================================================
# MAIN — chat centerpiece (+ optional tools panel)
# ===========================================================================
if st.session_state.show_tools:
    col_chat, col_tools = st.columns([2.1, 1.25], gap="large")
else:
    col_chat = st.container()
    col_tools = None

with col_chat:
    st.markdown("<div class='sm-h1'>Study Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='sm-muted'>Answers are grounded in your uploaded "
                "material, with sources cited.</div>", unsafe_allow_html=True)
    st.write("")

    # Welcome / empty state.
    if not st.session_state.chat:
        st.markdown(
            "<div class='sm-hero'><div class='big'>👋 Ask your sources anything</div>"
            "<div class='sub'>Grounded in your uploaded material · summaries · "
            "quizzes · translation · handwritten-notes checking</div></div>",
            unsafe_allow_html=True,
        )
        _all_ids = [s["id"] for s in _sources()]
        _target_ids = st.session_state.get("scope_sources", []) or _all_ids
        _chip_topics = _ensure_topics_for_scope(_target_ids)
        _chips = suggest_prompts(_chip_topics, limit=4)
        if _chips:
            st.caption("Try one of these:")
            sc = st.columns(2)
            for i, s in enumerate(_chips):
                if sc[i % 2].button(s, use_container_width=True, key=f"sugg{i}"):
                    st.session_state.pending_prompt = s
                    st.rerun()
        else:
            st.caption("📄 Upload a PDF to get started.")

    if st.session_state.pending_prompt:
        p = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        process_prompt(p)
        st.rerun()

    if st.session_state.chat:
        history = st.container(height=config.CHAT_HEIGHT, key="chat_history")
        with history:
            for mi, msg in enumerate(st.session_state.chat):
                avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])
                    cited = msg.get("cited_sources")
                    if cited:
                        st.caption("Sources")
                        ccols = st.columns(min(3, len(cited)))
                        for ci, c in enumerate(cited):
                            label, tip = _cite_label(c)
                            if ccols[ci % len(ccols)].button(
                                    label, key=f"cite_{mi}_{ci}", help=tip,
                                    use_container_width=True):
                                st.session_state.view_citation = c
                                st.session_state.preview_source = None
                                st.rerun()
                    elif msg.get("citations"):
                        st.markdown(_citations_html(msg["citations"]),
                                    unsafe_allow_html=True)

    srcs_now = _sources()
    id_to_name = {s["id"]: s["name"] for s in srcs_now}
    scope = st.multiselect(
        "Answer from these documents",
        options=list(id_to_name.keys()),
        default=[sid for sid in st.session_state.get("scope_sources", [])
                 if sid in id_to_name],
        format_func=lambda sid: _pretty(id_to_name.get(sid, "?")),
        placeholder="All documents",
        label_visibility="collapsed",
    )
    st.session_state.scope_sources = scope
    answering_from = ("all documents" if not scope
                      else ", ".join(_pretty(id_to_name.get(sid, "?")) for sid in scope))
    st.markdown(f"<div class='sm-muted' style='margin:2px 2px 8px'>"
                f"📎 <b>Answering from:</b> {answering_from}</div>",
                unsafe_allow_html=True)

    incoming = st.chat_input("Ask about your sources, or try 'summarize …', "
                             "'quiz me on …', 'translate …'")
    if incoming:
        process_prompt(incoming)
        st.rerun()

    if st.session_state.get("view_citation"):
        hdr = st.columns([0.75, 0.25])
        hdr[0].markdown("**📎 Citation**")
        if hdr[1].button("Close", key="close_cite_top", use_container_width=True):
            st.session_state.pop("view_citation", None)
            st.rerun()
        with st.container(height=500, border=True):
            _render_citation_viewer(st.session_state["view_citation"])
    elif st.session_state.get("preview_source"):
        hdr = st.columns([0.7, 0.3])
        hdr[0].markdown("**👁 Preview**")
        if hdr[1].button("Close preview", key="close_preview",
                         use_container_width=True):
            st.session_state.preview_source = None
            st.rerun()
        with st.container(height=500, border=True):
            _render_preview(st.session_state["preview_source"])


# ===========================================================================
# RIGHT — study tools (collapsible)
# ===========================================================================
if col_tools is not None:
    with col_tools:
        st.markdown("<div class='sm-h2'>🛠️ Study Tools</div>", unsafe_allow_html=True)
        st.markdown("<div class='sm-muted'>Generate study aids from your "
                    "sources.</div>", unsafe_allow_html=True)
        st.write("")
        _tool_topics = _scope_topics(
            st.session_state.get("scope_sources", []),
            [s["id"] for s in _sources()])
        _ph = f"e.g. {_tool_topics[0]}" if _tool_topics else "Enter a topic"
        with st.container(height=config.TOOLS_HEIGHT, key="tools_panel"):
            t_sum, t_quiz, t_trans, t_notes = st.tabs(
                ["📝 Summary", "❓ Quiz", "🌐 Translate", "✍️ Notes"])

            # Summary ----------------------------------------------------------
            with t_sum:
                st.markdown("<div class='sm-tool-head'>Topic summary</div>"
                            "<div class='sm-tool-desc'>A concise, cited revision summary.</div>",
                            unsafe_allow_html=True)
                with st.form("sum_form", clear_on_submit=False):
                    topic = st.text_input("Topic", key="sum_topic",
                                          placeholder=_ph,
                                          label_visibility="collapsed")
                    st.caption("Press Enter to summarize")
                    sum_go = st.form_submit_button("Generate summary",
                                                   use_container_width=True, type="primary")
                if sum_go and topic:
                    with st.spinner("Summarizing…"):
                        out = router.run(f"summarize {topic}")["result"]
                    st.markdown(f"<div class='sm-card'>{out.get('summary','')}</div>",
                                unsafe_allow_html=True)
                    if out.get("citations"):
                        st.markdown(_citations_html(out.get("citations")), unsafe_allow_html=True)

            # Quiz -------------------------------------------------------------
            with t_quiz:
                st.markdown("<div class='sm-tool-head'>Practice quiz</div>"
                            "<div class='sm-tool-desc'>Multiple-choice questions from your sources.</div>",
                            unsafe_allow_html=True)
                with st.form("quiz_form", clear_on_submit=False):
                    qtopic = st.text_input("Quiz topic", key="quiz_topic",
                                           placeholder=_ph,
                                           label_visibility="collapsed")
                    st.caption("Press Enter to generate quiz")
                    quiz_go = st.form_submit_button("Generate quiz",
                                                    use_container_width=True, type="primary")
                if quiz_go and qtopic:
                    with st.spinner("Writing questions…"):
                        out = router.run(f"quiz me on {qtopic}")["result"]
                    if out.get("note") and not out.get("questions"):
                        st.info(out["note"])
                    st.session_state.quiz_questions = out.get("questions", [])
                questions = st.session_state.quiz_questions
                if not questions:
                    st.caption("Generate a quiz to see interactive questions here.")
                for i, q in enumerate(questions):
                    st.markdown(f"**Q{i+1}. {q.question}**")
                    choice = st.radio("opts", q.options, key=f"q{i}", index=None,
                                      label_visibility="collapsed")
                    if choice is not None:
                        if q.options.index(choice) == q.answer_index:
                            st.success(f"✓ Correct. {q.explanation}  _{clean_float_pages(q.citation)}_")
                        else:
                            correct = q.options[q.answer_index]
                            st.error(f"✗ Answer: **{correct}**. {q.explanation}  _{clean_float_pages(q.citation)}_")
                    st.divider()

            # Translation ------------------------------------------------------
            with t_trans:
                st.markdown("<div class='sm-tool-head'>Translate</div>"
                            "<div class='sm-tool-desc'>Translate the latest answer or your own text.</div>",
                            unsafe_allow_html=True)
                _t_options = [
                    "中文 (Chinese)",
                    "English",
                    "Bahasa Melayu",
                    "தமிழ் (Tamil)",
                    "日本語 (Japanese)",
                ]
                _t_default = st.session_state.get("language", "English")
                if _t_default == "English":
                    _t_default = "中文 (Chinese)"
                target_lang = st.selectbox(
                    "Translate to",
                    _t_options,
                    index=_t_options.index(_t_default) if _t_default in _t_options else 0,
                    key="translate_target_lang",
                )
                default_text = st.session_state.get("last_answer", "")
                with st.form("trans_form", clear_on_submit=False):
                    to_translate = st.text_area("Text", value=default_text, key="trans_text",
                                                height=150, label_visibility="collapsed")
                    trans_go = st.form_submit_button(
                        f"Translate to {target_lang}",
                        use_container_width=True, type="primary"
                    )
                if trans_go and to_translate.strip():
                    with st.spinner("Translating…"):
                        if target_lang == "中文 (Chinese)":
                            from tools.translate import translate_to_chinese
                            res = translate_to_chinese(to_translate, client=client)
                            out_txt = res.get("translation", "")
                        else:
                            out_txt = client.chat(
                                f"Translate the following text accurately into {target_lang}. "
                                "Preserve technical terms where helpful. Output only the translation.",
                                to_translate,
                            )
                    st.markdown(f"<div class='sm-card'>{out_txt}</div>",
                                unsafe_allow_html=True)
                elif not default_text:
                    st.caption("Ask a question first, or paste text to translate.")

            # Notes checker ----------------------------------------------------
            with t_notes:
                st.markdown("<div class='sm-tool-head'>Handwritten notes checker</div>"
                            "<div class='sm-tool-desc'>Transcribe your notes and check them "
                            "against your sources.</div>", unsafe_allow_html=True)
                from vision import notes as _notes
                st.session_state.setdefault("notes_transcript", "")
                st.session_state.setdefault("notes_tx_conf", ("", ""))
                st.session_state.setdefault("notes_tx_failed", False)
                st.session_state.setdefault("notes_uncertain", 0)
                st.session_state.setdefault("notes_tx_cache", {})
                _gemini_available = bool(config.GEMINI_API_KEY)
                _privacy = _notes.PRIVACY_LINE
                if _gemini_available:
                    _privacy += (
                        " If you allow the backup service below, your photo may "
                        "also be sent to Google Gemini (Google AI Studio free tier); "
                        "Google may use free-tier content to improve its products.")
                st.caption("📸 Tip: straight-on, even lighting, dark ink on light paper.")
                st.caption(f"🔒 {_privacy}  Your photo is NOT stored unless you choose to save it.")
                img = st.file_uploader("Notes image", type=["png", "jpg", "jpeg"],
                                       key="notes_img", label_visibility="collapsed")
                _cur_img_id = hashlib.sha256(img.getvalue()).hexdigest() if img is not None else None
                if st.session_state.get("_last_notes_img") != _cur_img_id:
                    st.session_state["_last_notes_img"] = _cur_img_id
                    st.session_state.notes_transcript = ""
                    st.session_state.notes_edit = ""
                    st.session_state.notes_tx_conf = ("", "")
                    st.session_state.notes_tx_failed = False
                    st.session_state.notes_uncertain = 0
                    st.session_state.notes_dialog_cit = None
                    st.session_state.pop("notes_image", None)
                    st.session_state.pop(f"notes_result_{NOTEBOOK_ID}", None)
                careful = st.checkbox("Careful mode (slower, flags uncertain lines)",
                                      key="notes_careful")
                gemini_consent = (
                    _gemini_available
                    and st.checkbox(
                        "Allow backup AI service (Google Gemini) to read my photo "
                        "if the main service is unavailable",
                        key="notes_gemini_consent"))

                if img is not None and st.button("1 · Transcribe", key="notes_tx_btn",
                                                 use_container_width=True, type="primary"):
                    data_bytes = img.getvalue()
                    img_hash = hashlib.sha256(data_bytes).hexdigest()
                    tx_cache = st.session_state.notes_tx_cache
                    cached = tx_cache.get(img_hash)
                    outage = False
                    res = None
                    uncertain_n = 0
                    with st.status("Reading your notes…", expanded=False) as sstat:
                        try:
                            if cached:
                                res = dict(cached)
                                sstat.update(label="Loaded cached transcription")
                            else:
                                _status = {"label": "Reading your notes with the main service"}

                                def _worker():
                                    return _notes.transcribe_notes(
                                        data_bytes,
                                        client=client,
                                        on_status=lambda m: _status.__setitem__("label", m),
                                        gemini_consent=gemini_consent,
                                    )

                                t0 = time.monotonic()
                                with ThreadPoolExecutor(max_workers=1) as pool:
                                    fut = pool.submit(_worker)
                                    while not fut.done():
                                        elapsed = int(time.monotonic() - t0)
                                        sstat.update(label=f"{_status['label']} ({elapsed}s)…")
                                        time.sleep(0.5)
                                    res = fut.result()
                        except _notes.VisionOutage:
                            outage = True
                            logger.warning("transcribe_notes raised VisionOutage")
                        except Exception as _tx_exc:
                            outage = True
                            logger.warning("transcribe_notes raised: %s", _tx_exc)

                        text_ok = bool(
                            not outage
                            and res
                            and not res.get("outage")
                            and not res.get("used_fallback")
                            and (res.get("text") or "").strip()
                        )

                        if not text_ok and gemini_consent and config.GEMINI_API_KEY:
                            try:
                                sstat.update(label="Trying the backup service (Gemini)…")
                                from vision.gemini import transcribe_with_gemini
                                _gtxt = transcribe_with_gemini(
                                    data_bytes, _notes._TRANSCRIBE_PROMPT,
                                    on_status=lambda m: sstat.update(label=m))
                                if (_gtxt or "").strip():
                                    _gtxt = _notes._clean_latex_symbols(_gtxt)
                                    from vision.notes import transcription_confidence
                                    _lv, _rs = transcription_confidence(_gtxt)
                                    res = {
                                        "text": _gtxt,
                                        "used_fallback": False,
                                        "outage": False,
                                        "confidence": _lv,
                                        "confidence_reason": _rs,
                                        "strips": 1,
                                        "provider": "gemini",
                                    }
                                    outage = False
                                    text_ok = True
                                    sstat.update(label="Done (backup service)", state="complete")
                                else:
                                    outage = True
                                    sstat.update(label="Backup service returned empty text", state="error")
                            except Exception as _gem_exc:
                                logger.warning("Gemini fallback failed: %s", _gem_exc)
                                outage = True
                                sstat.update(label="Service unavailable", state="error")
                        elif not text_ok:
                            outage = True
                            sstat.update(label="Service unavailable", state="error")

                        if text_ok and not cached:
                            tx_cache[img_hash] = {
                                "text": res["text"],
                                "confidence": res.get("confidence", ""),
                                "confidence_reason": res.get("confidence_reason", ""),
                                "used_fallback": False,
                            }
                        if careful and text_ok and res.get("provider") != "gemini":
                            if cached and "uncertain" in cached:
                                uncertain_n = cached["uncertain"]
                            else:
                                sstat.update(label="Careful mode: second pass…")
                                res2 = _notes.transcribe_notes(
                                    data_bytes, client=client,
                                    temperature=config.NOTES_CAREFUL_TEMP, shift=40,
                                    on_status=lambda m: sstat.update(label=m))
                                if res2.get("outage"):
                                    outage = True
                                elif res2.get("text"):
                                    cmp = _notes.careful_compare(
                                        res["text"], res2.get("text", ""))
                                    uncertain_n = sum(1 for c in cmp if c["uncertain"])
                                    tx_cache[img_hash]["uncertain"] = uncertain_n
                        if text_ok:
                            sstat.update(label="Done", state="complete")

                    if outage or (res and res.get("outage")):
                        st.session_state.notes_tx_conf = ("", "")
                        st.session_state.notes_tx_failed = True
                        st.session_state.notes_uncertain = 0
                        st.warning(_notes.VISION_OUTAGE_MESSAGE)
                    elif res and not res.get("used_fallback") and (res.get("text") or "").strip():
                        st.session_state.notes_transcript = res["text"]
                        st.session_state.notes_edit = res["text"]
                        st.session_state.notes_tx_conf = (
                            res.get("confidence", ""), res.get("confidence_reason", ""))
                        st.session_state.notes_tx_failed = False
                        st.session_state.notes_uncertain = uncertain_n
                        st.session_state.notes_image = data_bytes
                    else:
                        st.session_state.notes_tx_conf = ("", "")
                        st.session_state.notes_tx_failed = True
                        st.session_state.notes_uncertain = 0
                        note = (res or {}).get("note") or (
                            "Could not read this photo right now. "
                            "You can type or paste your notes below.")
                        st.info(note)

                conf, reason = st.session_state.get("notes_tx_conf", ("", ""))
                if (conf and not st.session_state.get("notes_tx_failed")
                        and st.session_state.get("notes_transcript", "").strip()):
                    st.caption(f"Transcription confidence: **{conf}** — {reason}")
                if (st.session_state.get("notes_uncertain")
                        and not st.session_state.get("notes_tx_failed")):
                    st.caption(f"⚠️ Careful mode flagged "
                               f"{st.session_state.notes_uncertain} uncertain line(s).")
                with st.form("notes_check_form", clear_on_submit=False):
                    edited = st.text_area(
                        "Your notes (type, paste, or transcribe from a photo)",
                        value=st.session_state.notes_transcript,
                        key="notes_edit", height=200)
                    check_go = st.form_submit_button(
                        "2 · Check against selected sources",
                        use_container_width=True, type="primary")
                st.caption("Checked against: " + answering_from)

                if st.button("💾 Save notes to this notebook", key="notes_save",
                             use_container_width=True):
                    if not edited.strip():
                        st.info("Nothing to save yet. Add your notes first.")
                    else:
                        try:
                            nb = _ensure_notebook()
                            src = data.add_source(
                                OWNER_ID, nb, "handwritten-notes.jpg",
                                st.session_state.get("notes_image", b""),
                                source_type="handwritten", page_count=1, ext="jpg")
                            vstore.add_chunks(OWNER_ID, nb, src["id"],
                                              "handwritten-notes.jpg",
                                              [{"id": f"{src['id']}:0",
                                                "text": edited, "page": 1}],
                                              source_type="handwritten")
                            st.toast("Saved notes to this notebook", icon="💾")
                            st.rerun()
                        except Exception as e:
                            st.error("Could not save notes: "
                                     f"{getattr(e, 'user_message', 'please try again')}")

                if check_go:
                    if not edited.strip():
                        st.info("Nothing to check yet. Add your notes first.")
                    else:
                        try:
                            with st.status("Checking your notes…", expanded=True) as sstat:
                                res = _notes.check_notes(
                                    store=vstore, client=client, transcription=edited,
                                    sources=(scope or None), owner_id=OWNER_ID,
                                    notebook_id=NOTEBOOK_ID,
                                    status=lambda m: sstat.update(label=m))
                                sstat.update(label="Done", state="complete")
                        except Exception:
                            res = {"note": "Could not check your notes right now. Please try again."}
                        st.session_state[f"notes_result_{NOTEBOOK_ID}"] = res
                        try:
                            import json as _json
                            data.add_note_check(
                                OWNER_ID, NOTEBOOK_ID,
                                transcript=st.session_state.notes_transcript,
                                edited_text=edited,
                                report=_json.dumps({"summary": res.get("summary", {}),
                                                    "claims": res.get("claims", [])}))
                        except Exception:
                            pass

                _stored = st.session_state.get(f"notes_result_{NOTEBOOK_ID}")
                if _stored:
                    if _stored.get("page_mismatch"):
                        st.warning(_stored.get("report", ""))
                    elif _stored.get("claims"):
                        box = st.container(height=320)
                        with box:
                            st.markdown(_stored["report"])
                            for c in _stored["claims"]:
                                pg = _page_int(c.get("page"))
                                if c.get("source_id") and pg:
                                    if st.button(
                                            f"View p.{pg} — {_pretty(c['source_file'])}",
                                            key=f"ncite_{c.get('_order', id(c))}",
                                            use_container_width=True):
                                        st.session_state.notes_dialog_cit = {
                                            "source_id": c["source_id"],
                                            "source_file": c["source_file"],
                                            "page": pg, "text": c.get("text", "")}
                        if _stored.get("missing_points"):
                            st.markdown("**Points in your sources you didn't mention**")
                            for mp in _stored["missing_points"]:
                                pg = f" (p.{mp['page']})" if mp.get("page") else ""
                                st.markdown(f"- {mp['point']}{pg}")
                    elif _stored.get("note"):
                        st.info(_stored["note"])
                    else:
                        st.info("Nothing to check yet. Add your notes first.")

                if st.session_state.get("notes_dialog_cit"):
                    _notes_citation_dialog()
                    st.session_state.notes_dialog_cit = None