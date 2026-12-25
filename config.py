"""Central configuration for StudyMate.

Holds model names, resource/rate limits, paths, the study-friendly theme, and a
single ``_get`` helper that reads settings from the environment first and then
Streamlit secrets — so the same code runs locally (.env) and on Streamlit Cloud.

No GPU is needed: all inference is NVIDIA NIM cloud (OpenAI-compatible endpoint).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")
load_dotenv()  # also current working dir as fallback


def _get(name: str, default=None):
    """Read a setting from the environment, falling back to Streamlit secrets."""
    val = os.environ.get(name)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st  # only present in the dashboard

        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# NVIDIA NIM (cloud)
# ---------------------------------------------------------------------------
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_API_KEY: Optional[str] = _get("NVIDIA_API_KEY")

# Model roles. Confirmed live at build time; fall back if retired.
# - Vision:   reads an uploaded image + prompt (handwritten notes).
# - Chat:     answers, summaries, quizzes, EN->ZH translation.
# - Translate: optional dedicated EN->ZH model.
# In v2 embeddings happen INSIDE Pinecone (text-embedding-3-large @1024), so the
# app has NO NVIDIA embedder (Stage 3 removed the Chroma dev path entirely).
VISION_MODEL = _get("VISION_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
# Switchable alternatives (PRD 8.1 / 9.2):
#   nvidia/nemotron-3.5-super-vl-120b-a12b, meta/llama-3.2-90b-vision-instruct
CHAT_MODEL = _get("CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# Optional dedicated translation model (used by the EN->ZH tool if available).
TRANSLATE_MODEL = _get("TRANSLATE_MODEL", "nvidia/riva-translate-4b-instruct-v2")
# Optional reranker, OFF by default (only if a free endpoint is confirmed).
RERANK_MODEL = _get("RERANK_MODEL")  # None unless explicitly set
# Legacy embed model name. v2 does NOT embed (Pinecone does), so this is unused
# by the deployed path; kept only so the dormant NvidiaClient.embed /
# probe_models.py references don't break if invoked.
EMBED_MODEL = _get("EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b")

# Generation options.
CHAT_TEMPERATURE = float(_get("CHAT_TEMPERATURE", "0.3"))
CHAT_MAX_TOKENS = int(_get("CHAT_MAX_TOKENS", "1024"))
LLM_TIMEOUT = float(_get("LLM_TIMEOUT", "45"))
# Reasoning models "think" before answering; for a study tool we want direct
# answers (thinking can eat the whole token budget and return empty content).
# Keep OFF by default; set true to see richer reasoning at the cost of speed.
CHAT_ENABLE_THINKING = str(_get("CHAT_ENABLE_THINKING", "false")).strip().lower() in (
    "1", "true", "yes", "on"
)


# ---------------------------------------------------------------------------
# Rate limiting (NVIDIA free tier ~40 requests/min)
# ---------------------------------------------------------------------------
# Minimum seconds between any two NVIDIA requests (1.5s ~ 40/min, with margin).
MIN_REQUEST_INTERVAL = float(_get("MIN_REQUEST_INTERVAL", "1.6"))
# Exponential backoff on HTTP 429 / transient errors.
MAX_RETRIES = int(_get("MAX_RETRIES", "4"))
BACKOFF_BASE_SECONDS = float(_get("BACKOFF_BASE_SECONDS", "2.0"))
# How many chunks to send per upsert (small batches avoid request timeouts on
# large uploads; Pinecone embeds server-side so this bounds request size).
EMBED_BATCH_SIZE = int(_get("EMBED_BATCH_SIZE", "8"))


# ---------------------------------------------------------------------------
# Retrieval / chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(_get("CHUNK_SIZE", "900"))          # characters per chunk
CHUNK_OVERLAP = int(_get("CHUNK_OVERLAP", "150"))    # overlap between chunks
TOP_K = int(_get("TOP_K", "5"))                      # passages retrieved per query

# Relevance gate (Stage 1): passages weaker than this are dropped BEFORE
# generation, so weak/irrelevant matches never reach the answer or the notes
# checker. Scored as a 0..1 relevance where 1 = closest; relevance = 1 -
# distance (cosine). Tuned on the eval/ question test set. Raising it makes the
# app stricter (more "not covered"); lowering it is more permissive.
RELEVANCE_THRESHOLD = float(_get("RELEVANCE_THRESHOLD", "0.15"))


# ---------------------------------------------------------------------------
# Vector database — Pinecone ONLY (Stage 3 removed the local Chroma path).
# Document index with integrated embedding (text-embedding-3-large @1024,
# cosine). Pinecone embeds the "chunk_text" field server-side, so the app sends
# plain TEXT and never calls an embedding model. v2 uses ONE namespace: "notes".
# When no key is set, store.py falls back to an in-memory store (tests/dev only).
# ---------------------------------------------------------------------------
PINECONE_API_KEY: Optional[str] = _get("PINECONE_API_KEY")
PINECONE_INDEX = _get("PINECONE_INDEX", "studymate")
PINECONE_NAMESPACE = _get("PINECONE_NAMESPACE", "notes")

# Uploads kept small so the free tier stays responsive.
MAX_UPLOAD_MB = int(_get("MAX_UPLOAD_MB", "20"))
# Handwritten pages need resolution to read; PRD 6.6 starts at a long edge of
# ~1500-2000px. Raised from v1's 1024.
MAX_IMAGE_PX = int(_get("MAX_IMAGE_PX", "2000"))     # longest side, resized down


# ---------------------------------------------------------------------------
# Handwritten-notes checker (Stage 5). All tunable by env/secrets.
# ---------------------------------------------------------------------------
NOTES_MAX_EDGE = int(_get("NOTES_MAX_EDGE", "2000"))       # cap long edge (px)
NOTES_SPLIT = str(_get("NOTES_SPLIT", "auto")).strip().lower()  # auto|off
NOTES_MAX_STRIPS = int(_get("NOTES_MAX_STRIPS", "4"))
NOTES_STRIP_OVERLAP = float(_get("NOTES_STRIP_OVERLAP", "0.05"))  # ~5%
NOTES_TALL_RATIO = float(_get("NOTES_TALL_RATIO", "1.6"))  # h/w over this => split
NOTES_MAX_CLAIMS = int(_get("NOTES_MAX_CLAIMS", "12"))
NOTES_CLAIMS_PER_BATCH = int(_get("NOTES_CLAIMS_PER_BATCH", "4"))
NOTES_MIN_MATCH_RATIO = float(_get("NOTES_MIN_MATCH_RATIO", "0.3"))  # off-topic gate
NOTES_QUOTE_MAX_WORDS = int(_get("NOTES_QUOTE_MAX_WORDS", "25"))
# Transcription confidence thresholds on the share of [?] words.
NOTES_CONF_MED = float(_get("NOTES_CONF_MED", "0.03"))   # >0 .. MED => High-ish
NOTES_CONF_LOW = float(_get("NOTES_CONF_LOW", "0.10"))   # >= LOW => Low
# Careful-mode second pass + line similarity below which a line is "uncertain".
NOTES_CAREFUL_TEMP = float(_get("NOTES_CAREFUL_TEMP", "0.4"))
NOTES_LINE_SIM_THRESHOLD = float(_get("NOTES_LINE_SIM_THRESHOLD", "0.7"))
# Vision-timeout / circuit-breaker settings (Part A)
VISION_CONNECT_TIMEOUT = float(_get("VISION_CONNECT_TIMEOUT", "5"))
VISION_READ_TIMEOUT = float(_get("VISION_READ_TIMEOUT", "40"))
CHAT_READ_TIMEOUT = float(_get("CHAT_READ_TIMEOUT", "60"))
# Budget for the primary (NVIDIA) vision path when a backup provider is consented.
# If NVIDIA exhausts this budget (timeout counts as transient), switch to backup.
VISION_PRIMARY_BUDGET = float(_get("VISION_PRIMARY_BUDGET", "30"))
# How many consecutive transient failures on the primary before circuit-breaks.
PROVIDER_FAIL_THRESHOLD = int(_get("PROVIDER_FAIL_THRESHOLD", "2"))
PROVIDER_COOLDOWN = float(_get("PROVIDER_COOLDOWN", "120"))   # seconds
# Overall deadline for one full transcription (all strips + fallback).
NOTES_DEADLINE = float(_get("NOTES_DEADLINE", "90"))
# Gemini (Google AI Studio free tier) — optional backup vision provider.
GEMINI_API_KEY: Optional[str] = _get("GEMINI_API_KEY")

def _parse_gemini_models(env_key: str, singular_key: str, default: str):
    raw = _get(env_key) or _get(singular_key) or default
    return [m.strip().lstrip().removeprefix("models/") for m in raw.split(",") if m.strip()]

_DEFAULT_GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite"
GEMINI_VISION_MODELS = _parse_gemini_models("GEMINI_VISION_MODELS", "GEMINI_VISION_MODEL", _DEFAULT_GEMINI_MODELS)
GEMINI_CHAT_MODELS = _parse_gemini_models("GEMINI_CHAT_MODELS", "GEMINI_CHAT_MODEL", _DEFAULT_GEMINI_MODELS)
# Legacy single-model aliases kept for backwards compat.
GEMINI_VISION_MODEL = GEMINI_VISION_MODELS[0] if GEMINI_VISION_MODELS else "gemini-3.5-flash-lite"
GEMINI_CHAT_MODEL = GEMINI_CHAT_MODELS[0] if GEMINI_CHAT_MODELS else "gemini-3.5-flash-lite"
GEMINI_FREE_TIER = str(_get("GEMINI_FREE_TIER", "true")).lower() in ("1", "true", "yes")
GEMINI_RPM = int(_get("GEMINI_RPM", "8"))
GEMINI_DAILY_BUDGET = int(_get("GEMINI_DAILY_BUDGET", "400"))
GEMINI_SPLIT = str(_get("GEMINI_SPLIT", "off")).lower()
VISION_MODELS = [m.strip() for m in str(_get("VISION_MODELS", "")).split(",") if m.strip()]
# Fallback vision models tried (in order) only after retries on the main model
# fail with a transient outage (502/503/504).
VISION_FALLBACK_MODELS = [m.strip() for m in
                          str(_get("VISION_FALLBACK_MODELS", "")).split(",") if m.strip()]
# Transient-outage retry waits (seconds) for the vision service.
VISION_RETRY_WAITS = [3, 8, 20]

# Fixed-height scrollable panels (px) so the page itself doesn't scroll.
CHAT_HEIGHT = int(_get("CHAT_HEIGHT", "650"))
TOOLS_HEIGHT = int(_get("TOOLS_HEIGHT", "650"))
LIBRARY_HEIGHT = int(_get("LIBRARY_HEIGHT", "320"))
# How many previous chat turns to send to the model for context.
CHAT_HISTORY_TURNS = int(_get("CHAT_HISTORY_TURNS", "6"))
# Rewrite a follow-up question into a standalone query before retrieval.
CHAT_FOLLOWUP_REWRITE = str(_get("CHAT_FOLLOWUP_REWRITE", "true")).lower() in (
    "1", "true", "yes")


# ---------------------------------------------------------------------------
# Supabase (accounts, chats, files) — SERVER-SIDE ONLY. The service key must
# never reach the browser. Used from Stage 2 onward; read here so config stays
# the single source of truth.
# ---------------------------------------------------------------------------
SUPABASE_URL: Optional[str] = _get("SUPABASE_URL")
SUPABASE_SERVICE_KEY: Optional[str] = _get("SUPABASE_SERVICE_KEY")


# ---------------------------------------------------------------------------
# Study-friendly theme (calming green + blue, off-white base, amber highlight)
# ---------------------------------------------------------------------------
# Premium AI-SaaS palette (indigo primary, slate text, soft off-white base).
THEME = {
    "primary": "#4f46e5",       # sophisticated indigo
    "primary_soft": "#eef2ff",  # indigo tint for surfaces/hover
    "secondary": "#2563eb",     # supporting blue
    "background": "#f8fafc",    # soft off-white
    "surface": "#ffffff",
    "accent": "#6366f1",
    "success": "#10b981",       # soft emerald
    "text": "#1e293b",          # dark slate
    "text_muted": "#64748b",    # muted slate
    "border": "#e2e8f0",        # light gray
}


def api_key_is_valid(api_key: Optional[str] = None) -> bool:
    key = api_key if api_key is not None else NVIDIA_API_KEY
    return isinstance(key, str) and key.strip() != ""
