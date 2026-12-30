"""StudyMate — AI Lecture Assistant (premium redesign, Streamlit).

A unified learning workspace:
- LEFT sidebar  : branding, New Chat, Chat History (with rename), Language,
                  source library (select + status), upload.
- CENTER        : the AI study assistant — welcome screen with suggested
                  prompts, a clean conversation, and Perplexity-style citations
                  that show ONLY the sources the answer actually used.
- RIGHT panel   : collapsible study tools (Summary, Quiz, Notes Checker).
                  (Translation is controlled globally via the sidebar Language
                  setting, which translates both the UI and AI responses.)

All backend logic is preserved: NVIDIA NIM via nvidia_client, Chroma/Pinecone
retrieval, the LangGraph router, and every study tool.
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


# ===========================================================================
# UI Translation Dictionary (Full-screen i18n for supported languages)
# ===========================================================================
_UI_TEXT = {
    "English": {
        "brand_tag": "AI Lecture Assistant",
        "new_chat": "✦  New chat",
        "chat_history": "🕘 Chat History",
        "no_saved_chats": "No saved chats in this notebook yet.",
        "rename_chat_ph": "New chat title…",
        "rename_chat_btn": "Rename current chat",
        "rename_chat_err": "Enter a title first.",
        "chat_renamed": "Chat renamed",
        "language_label": "🌐 Language",
        "language_help": "Translates the interface and AI answers.",
        "download_chat": "⬇ Download chat",
        "clear_chat": "🗑 Clear chat",
        "clear_chat_warn": "Clear this notebook's chat history from the screen? (Saved messages in Supabase are kept.)",
        "clear_btn": "Clear",
        "cancel_btn": "Cancel",
        "notebooks_h": "📓 Notebooks",
        "last_opened": "Last opened",
        "rename_del_nb": "Rename / delete this notebook",
        "nb_name_ph": "Notebook name",
        "press_enter_save": "Press Enter to save",
        "save_name": "Save name",
        "delete_btn": "Delete",
        "delete_all": "Delete everything",
        "no_nbs": "No notebooks yet — upload a PDF to create your first one.",
        "new_nb": "➕ New notebook",
        "press_enter_create": "Press Enter to create",
        "create_btn": "Create",
        "library_h": "📚 Your Library",
        "search_ph": "Search materials…",
        "docs_count": "{shown} of {total} documents",
        "preview_btn": "Preview",
        "add_mat_h": "⬆️ Add material",
        "upload_pdf": "Upload a PDF",
        "status_h": "Status",
        "ai_online": "AI online",
        "docs_in_nb": "{n} documents in this notebook",
        "vision_ready": "Vision ready",
        "vision_unavail": "Vision unavailable",
        "show_tools": "Show study tools",
        "account_h": "👤 Account",
        "signed_in_as": "Signed in as {email}",
        "sign_out": "Sign out",
        "delete_acct": "Delete my account",
        "main_h1": "Study Assistant",
        "main_sub": "Answers are grounded in your uploaded material, with sources cited.",
        "hero_big": "👋 Ask your sources anything",
        "hero_sub": "Grounded in your uploaded material · summaries · quizzes · handwritten-notes checking",
        "try_one": "Try one of these:",
        "upload_hint": "📄 Upload a PDF to get started.",
        "all_docs": "All documents",
        "answering_from": "Answering from:",
        "chat_input_ph": "Ask about your sources, or try 'summarize …', 'quiz me on …'",
        "tools_h": "🛠️ Study Tools",
        "tools_sub": "Generate study aids from your sources.",
        "tab_sum": "📝 Summary",
        "tab_quiz": "❓ Quiz",
        "tab_notes": "✍️ Notes",
        "sum_head": "Topic summary",
        "sum_desc": "A concise, cited revision summary.",
        "sum_enter": "Press Enter to summarize",
        "sum_btn": "Generate summary",
        "quiz_head": "Practice quiz",
        "quiz_desc": "Multiple-choice questions from your sources.",
        "quiz_enter": "Press Enter to generate quiz",
        "quiz_btn": "Generate quiz",
        "quiz_empty": "Generate a quiz to see interactive questions here.",
        "notes_head": "Handwritten notes checker",
        "notes_desc": "Transcribe your notes and check them against your sources.",
        "notes_btn_tx": "1 · Transcribe",
        "notes_btn_check": "2 · Check against selected sources",
        "notes_btn_save": "💾 Save notes to this notebook",
        "searching": "Searching your sources…",
        "translating": "Translating to {lang}…",
        "greeting": (
            "Hey there! 👋 I'm StudyMate, ready to help you revise. "
            "Ask me anything about your uploaded notes, or try **\"summarize …\"**, "
            "or **\"quiz me on …\"**."
        ),
        "thanks": "You're welcome! Let me know if you want to explore anything else in your notes or try a quick quiz.",
        "sources_label": "Sources",
        "close_btn": "Close",
        "close_preview": "Close preview",
        "enter_topic": "Enter a topic",
    },
    "中文 (Chinese)": {
        "brand_tag": "AI 课程学习助手",
        "new_chat": "✦  新建对话",
        "chat_history": "🕘 对话历史",
        "no_saved_chats": "此笔记本暂无保存的对话。",
        "rename_chat_ph": "输入新对话标题…",
        "rename_chat_btn": "重命名当前对话",
        "rename_chat_err": "请先输入标题。",
        "chat_renamed": "对话已重命名",
        "language_label": "🌐 语言",
        "language_help": "翻译界面文字以及 AI 的回复内容。",
        "download_chat": "⬇ 下载对话",
        "clear_chat": "🗑 清空对话",
        "clear_chat_warn": "清空当前屏幕上的对话记录？（Supabase 中已保存的消息仍会保留。）",
        "clear_btn": "清空",
        "cancel_btn": "取消",
        "notebooks_h": "📓 笔记本",
        "last_opened": "上次打开",
        "rename_del_nb": "重命名 / 删除此笔记本",
        "nb_name_ph": "笔记本名称",
        "press_enter_save": "按回车保存",
        "save_name": "保存名称",
        "delete_btn": "删除",
        "delete_all": "全部删除",
        "no_nbs": "暂无笔记本 — 上传 PDF 以创建你的第一个笔记本。",
        "new_nb": "➕ 新建笔记本",
        "press_enter_create": "按回车创建",
        "create_btn": "创建",
        "library_h": "📚 我的资料库",
        "search_ph": "搜索资料…",
        "docs_count": "共 {total} 份文档（显示 {shown} 份）",
        "preview_btn": "预览",
        "add_mat_h": "⬆️ 添加资料",
        "upload_pdf": "上传 PDF",
        "status_h": "状态",
        "ai_online": "AI 在线",
        "docs_in_nb": "此笔记本有 {n} 份文档",
        "vision_ready": "视觉识别就绪",
        "vision_unavail": "视觉识别不可用",
        "show_tools": "显示学习工具",
        "account_h": "👤 账户",
        "signed_in_as": "当前登录：{email}",
        "sign_out": "退出登录",
        "delete_acct": "删除我的账户",
        "main_h1": "学习助手",
        "main_sub": "回答严格基于你上传的资料，并标注来源。",
        "hero_big": "👋 向你的学习资料提问",
        "hero_sub": "基于上传资料回答 · 摘要总结 · 练习测验 · 手写笔记检查",
        "try_one": "试试这些问题：",
        "upload_hint": "📄 上传 PDF 即可开始。",
        "all_docs": "所有文档",
        "answering_from": "当前参考：",
        "chat_input_ph": "向你的资料提问，或输入“summarize …”、“quiz me on …”",
        "tools_h": "🛠️ 学习工具",
        "tools_sub": "根据你的资料生成学习辅助内容。",
        "tab_sum": "📝 摘要",
        "tab_quiz": "❓ 测验",
        "tab_notes": "✍️ 笔记",
        "sum_head": "主题摘要",
        "sum_desc": "简明扼要、附带来源引用的复习摘要。",
        "sum_enter": "按回车生成摘要",
        "sum_btn": "生成摘要",
        "quiz_head": "练习测验",
        "quiz_desc": "根据你的资料生成选择题。",
        "quiz_enter": "按回车生成测验",
        "quiz_btn": "生成测验",
        "quiz_empty": "生成测验后，这里将显示交互式题目。",
        "notes_head": "手写笔记检查器",
        "notes_desc": "识别手写笔记并与你的资料进行核对。",
        "notes_btn_tx": "1 · 识别文字",
        "notes_btn_check": "2 · 与所选资料核对",
        "notes_btn_save": "💾 保存笔记到此笔记本",
        "searching": "正在检索你的资料…",
        "translating": "正在翻译为 {lang}…",
        "greeting": (
            "嗨！👋 我是 StudyMate，随时陪你复习。"
            "你可以问我关于笔记的任何问题，或者试试 **“总结 …”** 或 **“出题考我 …”**。"
        ),
        "thanks": "不客气！如果你还想继续复习笔记或做个小测验，随时告诉我。",
        "sources_label": "来源",
        "close_btn": "关闭",
        "close_preview": "关闭预览",
        "enter_topic": "输入主题",
    },
    "Bahasa Melayu": {
        "brand_tag": "Pembantu Kuliah AI",
        "new_chat": "✦  Sembang baharu",
        "chat_history": "🕘 Sejarah Sembang",
        "no_saved_chats": "Tiada sembang disimpan dalam buku nota ini lagi.",
        "rename_chat_ph": "Tajuk sembang baharu…",
        "rename_chat_btn": "Namakan semula sembang",
        "rename_chat_err": "Masukkan tajuk dahulu.",
        "chat_renamed": "Sembang dinamakan semula",
        "language_label": "🌐 Bahasa",
        "language_help": "Menterjemah antaramuka dan jawapan AI.",
        "download_chat": "⬇ Muat turun sembang",
        "clear_chat": "🗑 Padam sembang",
        "clear_chat_warn": "Padam sejarah sembang dari skrin? (Mesej dalam Supabase masih disimpan.)",
        "clear_btn": "Padam",
        "cancel_btn": "Batal",
        "notebooks_h": "📓 Buku Nota",
        "last_opened": "Terakhir dibuka",
        "rename_del_nb": "Namakan semula / padam buku nota",
        "nb_name_ph": "Nama buku nota",
        "press_enter_save": "Tekan Enter untuk simpan",
        "save_name": "Simpan nama",
        "delete_btn": "Padam",
        "delete_all": "Padam semua",
        "no_nbs": "Tiada buku nota lagi — muat naik PDF untuk bermula.",
        "new_nb": "➕ Buku nota baharu",
        "press_enter_create": "Tekan Enter untuk cipta",
        "create_btn": "Cipta",
        "library_h": "📚 Perpustakaan Anda",
        "search_ph": "Cari bahan…",
        "docs_count": "{shown} daripada {total} dokumen",
        "preview_btn": "Pratonton",
        "add_mat_h": "⬆️ Tambah bahan",
        "upload_pdf": "Muat naik PDF",
        "status_h": "Status",
        "ai_online": "AI dalam talian",
        "docs_in_nb": "{n} dokumen dalam buku nota ini",
        "vision_ready": "Visi sedia",
        "vision_unavail": "Visi tidak tersedia",
        "show_tools": "Papar alat belajar",
        "account_h": "👤 Akaun",
        "signed_in_as": "Log masuk sebagai {email}",
        "sign_out": "Log keluar",
        "delete_acct": "Padam akaun saya",
        "main_h1": "Pembantu Belajar",
        "main_sub": "Jawapan berdasarkan bahan muat naik anda, lengkap dengan sumber.",
        "hero_big": "👋 Tanya sumber anda apa sahaja",
        "hero_sub": "Berdasarkan bahan anda · ringkasan · kuiz · semakan nota tulisan tangan",
        "try_one": "Cuba salah satu ini:",
        "upload_hint": "📄 Muat naik PDF untuk bermula.",
        "all_docs": "Semua dokumen",
        "answering_from": "Menjawab daripada:",
        "chat_input_ph": "Tanya tentang sumber anda, atau cuba 'summarize …', 'quiz me on …'",
        "tools_h": "🛠️ Alat Belajar",
        "tools_sub": "Jana bahan ulang kaji daripada sumber anda.",
        "tab_sum": "📝 Ringkasan",
        "tab_quiz": "❓ Kuiz",
        "tab_notes": "✍️ Nota",
        "sum_head": "Ringkasan topik",
        "sum_desc": "Ringkasan ulang kaji ringkas berserta sumber.",
        "sum_enter": "Tekan Enter untuk ringkaskan",
        "sum_btn": "Jana ringkasan",
        "quiz_head": "Kuiz latihan",
        "quiz_desc": "Soalan aneka pilihan daripada sumber anda.",
        "quiz_enter": "Tekan Enter untuk jana kuiz",
        "quiz_btn": "Jana kuiz",
        "quiz_empty": "Jana kuiz untuk melihat soalan interaktif di sini.",
        "notes_head": "Penyemak nota tulisan tangan",
        "notes_desc": "Transkripsi nota anda dan semak dengan sumber.",
        "notes_btn_tx": "1 · Transkripsi",
        "notes_btn_check": "2 · Semak dengan sumber dipilih",
        "notes_btn_save": "💾 Simpan nota ke buku nota ini",
        "searching": "Mencari dalam sumber anda…",
        "translating": "Menterjemah ke {lang}…",
        "greeting": (
            "Hai! 👋 Saya StudyMate, sedia membantu anda mengulang kaji. "
            "Tanya apa sahaja tentang nota anda, atau cuba **\"summarize …\"** atau **\"quiz me on …\"**."
        ),
        "thanks": "Sama-sama! Beritahu saya jika anda mahu ulang kaji topik lain atau cuba kuiz.",
        "sources_label": "Sumber",
        "close_btn": "Tutup",
        "close_preview": "Tutup pratonton",
        "enter_topic": "Masukkan topik",
    },
}


def _tr(key: str, **kwargs) -> str:
    """Return UI text for the active language, falling back to English."""
    lang = st.session_state.get("language", "English")
    table = _UI_TEXT.get(lang) or _UI_TEXT["English"]
    txt = table.get(key, _UI_TEXT["English"].get(key, key))
    return txt.format(**kwargs) if kwargs else txt


def format_sgt(iso_str: str) -> str:
    """Format an ISO-8601 UTC timestamp as 'DD Mon YYYY HH:MM SGT'."""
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
        return (iso_str or "").replace("T", " ")[:16] + " UTC"


from ingest.topics import LocalTopicsCache
from modes import friendly_error
from nvidia_client import NvidiaClient
from rag.suggestions import suggest_prompts, topics_for_sample
from store import clean_float_pages, make_store

st.set_page_config(page_title="StudyMate — AI Lecture Assistant",
                   page_icon="🎓", layout="wide",
                   initial_sidebar_state="auto")

_THEME_DEFAULTS = {
    "primary": "#4f46e5", "primary_soft": "#eef2ff", "secondary": "#2563eb",
    "background": "#f8fafc", "surface": "#ffffff", "accent": "#6366f1",
    "success": "#10b981", "text": "#1e293b", "text_muted": "#64748b",
    "border": "#e2e8f0",
}
T = {**_THEME_DEFAULTS, **getattr(config, "THEME", {})}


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

        .sm-h1 {{ font-size: 1.55rem; font-weight: 800; color: {T['text']};
                  letter-spacing: -0.02em; margin: 0; }}
        .sm-h2 {{ font-size: 1.05rem; font-weight: 700; color: {T['text']}; margin: 0 0 2px; }}
        .sm-muted {{ color: {T['text_muted']}; font-size: 0.86rem; }}

        .sm-brand {{ display:flex; align-items:center; gap:10px; margin-bottom:4px; }}
        .sm-logo {{ width:34px; height:34px; border-radius:9px;
                    background:linear-gradient(135deg,{T['primary']},{T['secondary']});
                    display:flex; align-items:center; justify-content:center;
                    color:white; font-size:1.1rem; font-weight:800; }}
        .sm-brand-name {{ font-weight:800; font-size:1.15rem; color:{T['text']};
                          letter-spacing:-0.02em; }}
        .sm-brand-tag {{ font-size:0.72rem; color:{T['text_muted']}; margin-top:-3px; }}

        .sm-src {{ display:flex; align-items:center; gap:8px; padding:8px 10px;
                   border:1px solid {T['border']}; border-radius:10px;
                   background:{T['surface']}; margin-bottom:6px; font-size:0.84rem;
                   color:{T['text']}; }}
        .sm-src.active {{ border-color:{T['primary']}; background:{T['primary_soft']}; }}
        .sm-src .doc {{ font-size:1rem; }}

        .sm-status {{ display:flex; align-items:center; gap:7px; font-size:0.8rem;
                      color:{T['text_muted']}; padding:3px 0; }}
        .dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
        .dot.ok {{ background:{T['success']}; }}
        .dot.warn {{ background:#f59e0b; }}

        .sm-chip {{ display:inline-block; background:{T['primary_soft']};
                    color:{T['primary']}; border:1px solid #c7d2fe;
                    padding:3px 10px; border-radius:999px; font-size:0.76rem;
                    font-weight:600; margin:3px 5px 0 0; }}

        .sm-hero {{ text-align:center; padding:34px 10px 12px; }}
        .sm-hero .big {{ font-size:1.7rem; font-weight:800; color:{T['text']};
                         letter-spacing:-0.02em; }}
        .sm-hero .sub {{ color:{T['text_muted']}; margin-top:6px; font-size:0.95rem; }}

        .sm-card {{ background:{T['surface']}; border:1px solid {T['border']};
                    border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(16,24,40,0.04); }}
        .sm-tool-head {{ font-weight:700; color:{T['text']}; font-size:0.98rem; }}
        .sm-tool-desc {{ color:{T['text_muted']}; font-size:0.82rem; margin-bottom:8px; }}

        .stButton > button {{ border-radius:10px; font-weight:600; border:1px solid {T['border']}; }}
        .stButton > button[kind="primary"] {{
            background:{T['primary']}; border-color:{T['primary']}; }}
        .stButton > button:hover {{ border-color:{T['primary']}; color:{T['primary']}; }}
        .stButton > button[kind="primary"]:hover {{ color:white; filter:brightness(1.05); }}

        .stChatInput textarea {{ border-radius:12px !important; }}
        [data-testid="InputInstructions"] {{ display:none !important; }}
        div[data-testid="stForm"] [data-testid="InputInstructions"] {{ display:none !important; }}

        @media (max-width: 768px) {{
          [data-testid="column"] {{ min-width: 100% !important; flex: 1 1 100% !important; }}
          [data-testid="stVerticalBlockBorderWrapper"] {{
            max-width: 100vw !important; overflow-x: hidden !important; }}
          .st-key-chat_history {{ height: 60vh !important; }}
          .st-key-tools_panel {{ height: 70vh !important; }}
          section[data-testid="stSidebar"] button {{ width: 100% !important; }}
          .block-container, .main {{ overflow-x: hidden !important; max-width: 100vw !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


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

OWNER_ID = auth.current_owner_id() or "local-dev-owner"


@st.cache_resource(show_spinner=False)
def get_client() -> NvidiaClient:
    return NvidiaClient()


@st.cache_resource(show_spinner=False)
def get_data_store(_vstore):
    return make_data_store(vector_deleter=_vstore)


@st.cache_resource(show_spinner=False)
def get_topics_cache():
    return LocalTopicsCache()


@st.cache_resource(show_spinner=False)
def get_vstore():
    return make_store()


client = get_client()
vstore = get_vstore()
topics_cache = get_topics_cache()
data = get_data_store(vstore)

if not getattr(data, "available", lambda: True)():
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
    try:
        nbs = data.list_notebooks(OWNER_ID)
        return nbs[0]["id"] if nbs else None
    except Exception:
        return None


def _ensure_notebook():
    nb_id = st.session_state.get("active_nb")
    if nb_id:
        return nb_id
    nb = data.get_or_create_default_notebook(OWNER_ID)
    st.session_state.active_nb = nb["id"]
    return nb["id"]


def _load_chat_history(notebook_id, thread_id=None):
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


st.session_state.setdefault("chat", [])
st.session_state.setdefault("active_thread", str(uuid.uuid4()))
st.session_state.setdefault("last_answer", "")
st.session_state.setdefault("quiz_questions", [])
st.session_state.setdefault("show_tools", True)
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("confirm_delete", None)
st.session_state.setdefault("scope_sources", [])
st.session_state.setdefault("notes_dialog_cit", None)
st.session_state.setdefault("language", "English")

if "active_nb" not in st.session_state:
    st.session_state.active_nb = _current_notebook_id()
NOTEBOOK_ID = st.session_state.active_nb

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


def _translate_output(text: str, lang: str) -> str:
    """Translate an AI-generated English answer/summary into ``lang``."""
    raw = (text or "").strip()
    if not raw or not lang or lang == "English":
        return text
    if raw.lower().startswith("this isn't covered"):
        return raw
    if lang == "中文 (Chinese)":
        from tools.translate import translate_to_chinese
        tr = translate_to_chinese(raw, client=client)
        return tr.get("translation") or raw
    tr = client.chat(
        f"Translate the following study answer accurately into {lang}. "
        "Keep all bracket citations like [1], [2] and formatting intact. "
        "Output only the translation.",
        raw,
    )
    return tr or raw


def _sources():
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
    try:
        row = data.get_source(owner_id, source_id)
        if not row or not row.get("file_path"):
            return None
        return data.get_file(owner_id, row["file_path"])
    except Exception:
        return None


def _render_preview(source_id):
    import preview as pv

    row = data.get_source(OWNER_ID, source_id)
    name = row.get("name", "document") if row else "document"
    st.markdown(f"**{_tr('preview_btn')} — {_pretty(name)}**")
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
    try:
        n = int(float(value))
        return n if n >= 1 else None
    except (TypeError, ValueError):
        return None


def _fmt_page(value) -> str:
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value) if value and str(value) != "?" else "?"


def _cite_label(c):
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
    base = name.rsplit(".", 1)[0]
    return base.replace("_", " ")


def _citations_html(cits) -> str:
    if not cits:
        return ""
    chips = "".join(f"<span class='sm-chip'>🔖 {c}</span>" for c in cits)
    return f"<div style='margin-top:8px'>{chips}</div>"


def _title_lines(pages) -> list:
    from rag.suggestions import _is_boilerplate

    lines = []
    for p in pages:
        first = next((ln.strip() for ln in (p.text or "").splitlines()
                      if ln.strip() and not _is_boilerplate(ln)), "")
        if first:
            lines.append(first)
    return lines


def _cache_topics_once(source_id: str, pages) -> None:
    if topics_cache.has(source_id):
        return
    titles = _title_lines(pages)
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
    ids = selected_ids if selected_ids else list(all_ids)
    return topics_cache.topics_for(ids)


def _ensure_topics_for_scope(ids: list) -> list:
    topics = topics_cache.topics_for(ids)
    if topics or not ids:
        return topics

    for sid in ids[:2]:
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
    cit = st.session_state.get("notes_dialog_cit")
    if not cit:
        st.write("No citation selected.")
        return
    _render_citation_viewer(cit)
    if st.button(_tr("close_btn"), key="ndlg_close", use_container_width=True):
        st.session_state.notes_dialog_cit = None
        st.rerun()


def _chat_to_markdown(messages: list, nb_name: str = "Chat") -> str:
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
        f"<div class='sm-brand'><div class='sm-logo'>🎓</div>"
        f"<div><div class='sm-brand-name'>StudyMate</div>"
        f"<div class='sm-brand-tag'>{_tr('brand_tag')}</div></div></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button(_tr("new_chat"), use_container_width=True, type="primary"):
        st.session_state.active_thread = str(uuid.uuid4())
        st.session_state.chat = []
        st.session_state.last_answer = ""
        st.session_state.pop("view_citation", None)
        st.session_state.notes_dialog_cit = None
        st.rerun()

    # -- Chat History viewer (one entry per chat thread + rename) ----------
    with st.expander(_tr("chat_history"), expanded=False):
        try:
            _threads = data.list_threads(OWNER_ID, NOTEBOOK_ID) if NOTEBOOK_ID else []
        except Exception:
            _threads = []
        if not _threads:
            st.caption(_tr("no_saved_chats"))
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
                        _tr("rename_chat_btn"),
                        value="",
                        placeholder=_tr("rename_chat_ph"),
                        label_visibility="collapsed",
                    )
                    if st.form_submit_button(_tr("rename_chat_btn"), use_container_width=True):
                        if _new_title.strip():
                            try:
                                data.rename_thread(OWNER_ID, NOTEBOOK_ID, _cur_tid, _new_title.strip())
                                st.toast(_tr("chat_renamed"), icon="✏️")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Could not rename chat: {getattr(e, 'user_message', 'try again')}")
                        else:
                            st.error(_tr("rename_chat_err"))

    # -- Language setting (translates UI + AI responses) -------------------
    _LANG_OPTIONS = [
        "English",
        "中文 (Chinese)",
        "Bahasa Melayu",
    ]
    _cur_lang = st.session_state.get("language", "English")
    _picked_lang = st.selectbox(
        _tr("language_label"),
        _LANG_OPTIONS,
        index=_LANG_OPTIONS.index(_cur_lang) if _cur_lang in _LANG_OPTIONS else 0,
        help=_tr("language_help"),
    )
    if _picked_lang != _cur_lang:
        st.session_state.language = _picked_lang
        st.rerun()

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
            _tr("download_chat"), data=_dl_md.encode("utf-8"),
            file_name="studymate_chat.md", mime="text/markdown",
            use_container_width=True)
        if st.button(_tr("clear_chat"), use_container_width=True):
            st.session_state["_confirm_clear_chat"] = True
        if st.session_state.get("_confirm_clear_chat"):
            st.warning(_tr("clear_chat_warn"))
            _cc = st.columns(2)
            if _cc[0].button(_tr("clear_btn"), key="clear_chat_yes", type="primary",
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
            if _cc[1].button(_tr("cancel_btn"), key="clear_chat_no",
                             use_container_width=True):
                st.session_state.pop("_confirm_clear_chat", None)
                st.rerun()

    # -- Notebooks (N1/N2): pick, create, rename, delete -------------------
    st.markdown(f"<div class='sm-h2' style='margin-top:14px'>{_tr('notebooks_h')}</div>",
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
        _picked_nb = next((x for x in _nbs if x["id"] == picked), {})
        _opened = _picked_nb.get("opened_at") or ""
        if _opened:
            st.caption(f"{_tr('last_opened')}: {format_sgt(_opened)}")
        if picked != st.session_state.active_nb:
            st.session_state.active_nb = picked
            st.rerun()

        st.session_state.setdefault("nb_rename_key", 0)
        with st.expander(_tr("rename_del_nb"),
                         expanded=not st.session_state.get("nb_edit_done", False)):
            with st.form(f"nb_rename_form_{picked}_{st.session_state.nb_rename_key}"):
                new_name = st.text_input(
                    "Name", value="",
                    placeholder=_tr("nb_name_ph"),
                    key=f"nb_rename_{picked}_{st.session_state.nb_rename_key}")
                st.caption(_tr("press_enter_save"))
                save_name = st.form_submit_button(_tr("save_name"), use_container_width=True)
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
            if st.button(_tr("delete_btn"), type="primary", use_container_width=True):
                st.session_state.confirm_delete_nb = picked
                st.rerun()

        _pend_nb = st.session_state.get("confirm_delete_nb")
        if _pend_nb and _pend_nb == picked:
            st.warning("Delete this notebook and ALL its sources, files, vectors "
                       "and chat history? This cannot be undone.")
            dc = st.columns(2)
            if dc[0].button(_tr("delete_all"), key="nb_del_yes",
                            type="primary", use_container_width=True):
                try:
                    data.delete_notebook(OWNER_ID, picked)
                finally:
                    st.session_state.confirm_delete_nb = None
                    st.session_state.active_nb = None
                    st.session_state.pop("_loaded_nb", None)
                st.rerun()
            if dc[1].button(_tr("cancel_btn"), key="nb_del_no", use_container_width=True):
                st.session_state.confirm_delete_nb = None
                st.rerun()
    else:
        st.caption(_tr("no_nbs"))

    if st.session_state.get("nb_edit_done"):
        st.session_state.nb_edit_done = False

    with st.expander(_tr("new_nb")):
        with st.form("new_nb_form", clear_on_submit=True):
            nb_name = st.text_input(_tr("nb_name_ph"), placeholder=_tr("nb_name_ph"))
            st.caption(_tr("press_enter_create"))
            if st.form_submit_button(_tr("create_btn"), use_container_width=True,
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

    st.markdown(f"<div class='sm-h2' style='margin-top:14px'>{_tr('library_h')}</div>",
                unsafe_allow_html=True)
    srcs = _sources()
    srcs_sorted = sorted(srcs, key=lambda s: s.get("created_at") or "", reverse=True)
    query = st.text_input("Search materials", placeholder=_tr("search_ph"),
                          label_visibility="collapsed")
    shown = ([s for s in srcs_sorted if query.lower() in s["name"].lower()]
             if query else srcs_sorted)
    st.caption(_tr("docs_count", shown=len(shown), total=len(srcs)))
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
            if btn_col1.button(_tr("preview_btn"), key=f"pv_{s['id']}", use_container_width=True):
                st.session_state.preview_source = (
                    None if _preview_open == s["id"] else s["id"])
                st.rerun()
            if btn_col2.button(_tr("delete_btn"), key=f"del_{s['id']}", use_container_width=True):
                st.session_state.confirm_delete = s["id"]
                st.rerun()

    pending = st.session_state.get("confirm_delete")
    _pending_name = _name_for(pending, srcs) if pending else ""
    if pending and any(s["id"] == pending for s in srcs):
        st.warning(f"Remove “{_pretty(_pending_name)}” from your library? "
                   "Its file, text and vectors will be deleted.")
        cc = st.columns(2)
        if cc[0].button(_tr("delete_btn"), key="confirm_del_yes",
                        type="primary", use_container_width=True):
            ok = data.delete_source(OWNER_ID, pending)
            topics_cache.delete(pending)
            st.session_state.confirm_delete = None
            st.toast(f"Removed {_pretty(_pending_name)}" if ok
                     else "Could not remove that document.", icon="🗑️")
            st.rerun()
        if cc[1].button(_tr("cancel_btn"), key="confirm_del_no", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

    st.markdown(f"<div class='sm-h2' style='margin-top:12px'>{_tr('add_mat_h')}</div>",
                unsafe_allow_html=True)
    st.session_state.setdefault("uploader_key", 0)
    up = st.file_uploader(_tr("upload_pdf"), type=["pdf"],
                          key=f"uploader_{st.session_state.uploader_key}",
                          label_visibility="collapsed")
    if up is not None:
        if st.button(f"➕ Add “{up.name}” to library",
                     use_container_width=True, type="primary"):
            bar = st.progress(0.0, text=f"Reading {up.name}…")
            file_bytes = up.getvalue()
            nb_id = _ensure_notebook()
            tmp = os.path.join(_ROOT, "uploads")
            os.makedirs(tmp, exist_ok=True)
            path = os.path.join(tmp, up.name)
            with open(path, "wb") as f:
                f.write(file_bytes)
            try:
                pages = load_pdf(path)
            finally:
                try:
                    os.remove(path)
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
                st.error(res.error)
            elif res.duplicate:
                st.info(f"“{up.name}” is already in your library.")
                st.session_state.uploader_key += 1
                st.rerun()
            else:
                _cache_topics_once(res.source["id"], pages)
                st.toast(f"Added {res.chunks_added} chunks from {up.name}", icon="✅")
                st.session_state.uploader_key += 1
                st.rerun()

    st.markdown(f"<div class='sm-h2' style='margin-top:14px'>{_tr('status_h')}</div>",
                unsafe_allow_html=True)
    ai_available = bool(getattr(client, "available", lambda: False)())
    ai_reason = "" if ai_available else getattr(client, "reason_unavailable",
                                                lambda: "unavailable")()
    doc_count = len(_sources())
    ai_dot = "ok" if ai_available else "warn"
    ai_txt = _tr("ai_online") if ai_available else f"Offline — {ai_reason}"
    vis_ok = ai_available and bool(config.VISION_MODEL)
    st.markdown(
        f"<div class='sm-status'><span class='dot {ai_dot}'></span>{ai_txt}</div>"
        f"<div class='sm-status'><span class='dot ok'></span>"
        f"{_tr('docs_in_nb', n=doc_count)}</div>"
        f"<div class='sm-status'><span class='dot {'ok' if vis_ok else 'warn'}'></span>"
        f"{_tr('vision_ready') if vis_ok else _tr('vision_unavail')}</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.session_state.show_tools = st.toggle(_tr("show_tools"),
                                            value=st.session_state.show_tools)

    st.markdown(f"<div class='sm-h2' style='margin-top:14px'>{_tr('account_h')}</div>",
                unsafe_allow_html=True)
    try:
        nb_count = len(data.list_notebooks(OWNER_ID))
        pages_used = data.count_pages(OWNER_ID)
        st.caption(quotas.summary_line(nb_count, pages_used))
    except Exception:
        st.caption("Account storage unavailable right now.")
    email = auth.current_email()
    if email:
        st.caption(_tr("signed_in_as", email=email))
    if auth.auth_enabled():
        if st.button(_tr("sign_out"), use_container_width=True):
            st.logout()
        with st.expander(_tr("delete_acct")):
            st.caption("Permanently removes your notebooks, files, vectors, "
                       "chats and records. This cannot be undone.")
            if st.text_input("Type DELETE to confirm", key="del_acct") == "DELETE":
                if st.button(_tr("delete_all"), type="primary",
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
        reply = _tr("thanks") if low.startswith(("thank", "thx")) else _tr("greeting")
        _append("assistant", reply)
        return
    try:
        lang = st.session_state.get("language", "English")
        with st.spinner(_tr("searching")):
            out = router.run(prompt)
        result = out.get("result") or {}
        if lang and lang != "English" and result.get("kind") in ("answer", "summary"):
            key = "answer" if result.get("kind") == "answer" else "summary"
            with st.spinner(_tr("translating", lang=lang)):
                result[key] = _translate_output(result.get(key, ""), lang)
        append_result(result)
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
    st.markdown(f"<div class='sm-h1'>{_tr('main_h1')}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sm-muted'>{_tr('main_sub')}</div>", unsafe_allow_html=True)
    st.write("")

    if not st.session_state.chat:
        st.markdown(
            f"<div class='sm-hero'><div class='big'>{_tr('hero_big')}</div>"
            f"<div class='sub'>{_tr('hero_sub')}</div></div>",
            unsafe_allow_html=True,
        )
        _all_ids = [s["id"] for s in _sources()]
        _target_ids = st.session_state.get("scope_sources", []) or _all_ids
        _chip_topics = _ensure_topics_for_scope(_target_ids)
        _chips = suggest_prompts(_chip_topics, limit=4)
        if _chips:
            st.caption(_tr("try_one"))
            sc = st.columns(2)
            for i, s in enumerate(_chips):
                if sc[i % 2].button(s, use_container_width=True, key=f"sugg{i}"):
                    st.session_state.pending_prompt = s
                    st.rerun()
        else:
            st.caption(_tr("upload_hint"))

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
                        st.caption(_tr("sources_label"))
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
        placeholder=_tr("all_docs"),
        label_visibility="collapsed",
    )
    st.session_state.scope_sources = scope
    answering_from = (_tr("all_docs") if not scope
                      else ", ".join(_pretty(id_to_name.get(sid, "?")) for sid in scope))
    st.markdown(f"<div class='sm-muted' style='margin:2px 2px 8px'>"
                f"📎 <b>{_tr('answering_from')}</b> {answering_from}</div>",
                unsafe_allow_html=True)

    incoming = st.chat_input(_tr("chat_input_ph"))
    if incoming:
        process_prompt(incoming)
        st.rerun()

    if st.session_state.get("view_citation"):
        hdr = st.columns([0.75, 0.25])
        hdr[0].markdown("**📎 Citation**")
        if hdr[1].button(_tr("close_btn"), key="close_cite_top", use_container_width=True):
            st.session_state.pop("view_citation", None)
            st.rerun()
        with st.container(height=500, border=True):
            _render_citation_viewer(st.session_state["view_citation"])
    elif st.session_state.get("preview_source"):
        hdr = st.columns([0.7, 0.3])
        hdr[0].markdown(f"**👁 {_tr('preview_btn')}**")
        if hdr[1].button(_tr("close_preview"), key="close_preview",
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
        st.markdown(f"<div class='sm-h2'>{_tr('tools_h')}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sm-muted'>{_tr('tools_sub')}</div>", unsafe_allow_html=True)
        st.write("")
        _tool_topics = _scope_topics(
            st.session_state.get("scope_sources", []),
            [s["id"] for s in _sources()])
        _ph = f"e.g. {_tool_topics[0]}" if _tool_topics else _tr("enter_topic")
        with st.container(height=config.TOOLS_HEIGHT, key="tools_panel"):
            t_sum, t_quiz, t_notes = st.tabs(
                [_tr("tab_sum"), _tr("tab_quiz"), _tr("tab_notes")])

            # Summary ----------------------------------------------------------
            with t_sum:
                st.markdown(f"<div class='sm-tool-head'>{_tr('sum_head')}</div>"
                            f"<div class='sm-tool-desc'>{_tr('sum_desc')}</div>",
                            unsafe_allow_html=True)
                with st.form("sum_form", clear_on_submit=False):
                    topic = st.text_input("Topic", key="sum_topic",
                                          placeholder=_ph,
                                          label_visibility="collapsed")
                    st.caption(_tr("sum_enter"))
                    sum_go = st.form_submit_button(_tr("sum_btn"),
                                                   use_container_width=True, type="primary")
                if sum_go and topic:
                    lang = st.session_state.get("language", "English")
                    with st.spinner("Summarizing…"):
                        out = router.run(f"summarize {topic}")["result"]
                    sum_text = _translate_output(out.get("summary", ""), lang)
                    st.markdown(f"<div class='sm-card'>{sum_text}</div>",
                                unsafe_allow_html=True)
                    if out.get("citations"):
                        st.markdown(_citations_html(out.get("citations")), unsafe_allow_html=True)

            # Quiz -------------------------------------------------------------
            with t_quiz:
                st.markdown(f"<div class='sm-tool-head'>{_tr('quiz_head')}</div>"
                            f"<div class='sm-tool-desc'>{_tr('quiz_desc')}</div>",
                            unsafe_allow_html=True)
                with st.form("quiz_form", clear_on_submit=False):
                    qtopic = st.text_input("Quiz topic", key="quiz_topic",
                                           placeholder=_ph,
                                           label_visibility="collapsed")
                    st.caption(_tr("quiz_enter"))
                    quiz_go = st.form_submit_button(_tr("quiz_btn"),
                                                    use_container_width=True, type="primary")
                if quiz_go and qtopic:
                    with st.spinner("Writing questions…"):
                        out = router.run(f"quiz me on {qtopic}")["result"]
                    if out.get("note") and not out.get("questions"):
                        st.info(out["note"])
                    st.session_state.quiz_questions = out.get("questions", [])
                questions = st.session_state.quiz_questions
                if not questions:
                    st.caption(_tr("quiz_empty"))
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

            # Notes checker ----------------------------------------------------
            with t_notes:
                st.markdown(f"<div class='sm-tool-head'>{_tr('notes_head')}</div>"
                            f"<div class='sm-tool-desc'>{_tr('notes_desc')}</div>",
                            unsafe_allow_html=True)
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

                if img is not None and st.button(_tr("notes_btn_tx"), key="notes_tx_btn",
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
                        _tr("notes_btn_check"),
                        use_container_width=True, type="primary")
                st.caption(f"{_tr('answering_from')} {answering_from}")

                if st.button(_tr("notes_btn_save"), key="notes_save",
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