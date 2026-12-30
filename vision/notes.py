"""Handwritten-notes checker (Stage 5). Accurate, honest, never relates
unrelated content.

Pipeline (all model calls go through the rate-limited NvidiaClient):
1. preprocess + optional strip split -> transcribe each strip -> join.
2. editable transcript (UI) -> on check, split into short claims (one chat call,
   tolerant JSON).
3. per claim: retrieve from store.py scoped to owner+notebook+selected sources,
   apply the relevance gate; claims with no passage over the gate are
   "Not in sources" with no model judgement.
4. off-topic gate: if too few claims match, say the page doesn't match and show
   no per-claim report.
5. judge matched claims in batches (JSON). Supported/Contradicted need a short
   exact quote + page, VERIFIED IN CODE against the retrieved passage text;
   failed Contradicted -> "Check this", failed Supported -> "Not in sources".
6. per-claim confidence; low confidence never shows as Contradicted.

Small pure functions are testable with fake clients and no network.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Callable, List, Optional

import config
from rag.retriever import gate_passages, retrieve

logger = logging.getLogger("studymate")

# Verdict labels.
SUPPORTED = "Supported"
CONTRADICTED = "Contradicted"
NOT_IN_SOURCES = "Not in sources"
UNREADABLE = "Unreadable"
CHECK_THIS = "Check this"

PAGE_MISMATCH = ("This page doesn't seem to match the sources in this notebook.")

PRIVACY_LINE = ("Your photo is sent to an AI service to read it. Don't upload "
                "pages with personal information.")

_TRANSCRIBE_PROMPT = (
    "Transcribe the handwriting in this image EXACTLY as written. "
    "Keep the original line breaks. Do NOT correct, explain or add anything. "
    "For any word you cannot read, write [?] in its place. "
    "Output ONLY the transcription. "
    "Never use LaTeX math notation (such as $\\rightarrow$, $\\neq$, $\\downarrow$, or $...$). "
    "Use plain Unicode symbols instead: →, ≠, ↓, ↑, ≤, ≥, and plain text."
)


# ===========================================================================
# Transcription confidence (share of [?] words) — thresholds in config.
# ===========================================================================
def transcription_confidence(text: str) -> tuple[str, str]:
    if not (text or "").strip():
        return "", ""
    words = max(1, len((text or "").split()))
    unreadable = (text or "").count("[?]")
    ratio = unreadable / words
    if unreadable == 0:
        return "High", "no unreadable words"
    if ratio < config.NOTES_CONF_MED:
        return "High", f"{unreadable} unreadable word(s)"
    if ratio < config.NOTES_CONF_LOW:
        return "Medium", f"{unreadable} unreadable word(s) — please review"
    return "Low", f"{unreadable} unreadable words — edit before checking"


# ===========================================================================
# Transcription (preprocess -> strips -> join). Isolated vision call.
# ===========================================================================
class VisionOutage(Exception):
    """The vision service is transiently unavailable (502/503/504)."""


VISION_OUTAGE_MESSAGE = (
    "The AI image-reading service is temporarily unavailable. This isn't caused "
    "by your photo. Try again later, or type or paste your notes below.")

# ---------------------------------------------------------------------------
# Circuit breaker (per process, not persisted across restarts)
# ---------------------------------------------------------------------------
_cb_lock = threading.Lock()
_cb_fail_count: int = 0
_cb_open_until: float = 0.0   # monotonic timestamp after which we retry again


def _cb_record_failure() -> None:
    global _cb_fail_count, _cb_open_until
    with _cb_lock:
        _cb_fail_count += 1
        if _cb_fail_count >= config.PROVIDER_FAIL_THRESHOLD:
            _cb_open_until = time.monotonic() + config.PROVIDER_COOLDOWN
            logger.info("Primary vision circuit breaker OPEN for %.0fs", config.PROVIDER_COOLDOWN)


def _cb_record_success() -> None:
    global _cb_fail_count, _cb_open_until
    with _cb_lock:
        _cb_fail_count = 0
        _cb_open_until = 0.0


def _cb_is_open() -> bool:
    with _cb_lock:
        if _cb_open_until and time.monotonic() < _cb_open_until:
            return True
        return False


def _is_transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in (502, 503, 504):
        return True
    t = str(exc).lower()
    return ("502" in t or "503" in t or "504" in t
            or "temporarily unavailable" in t or "content safety screening" in t)


def _retry_after(exc: Exception, default: float) -> float:
    """Honour a Retry-After header if the exception carries one."""
    for attr in ("response", "headers"):
        obj = getattr(exc, attr, None)
        hdrs = getattr(obj, "headers", obj) if obj is not None else None
        if hdrs:
            try:
                ra = hdrs.get("Retry-After")
                if ra is not None:
                    return min(float(ra), 30.0)
            except Exception:
                pass
    return default


def _call_one(client, prompt, image_bytes, *, mime, temperature, model=None):
    """Single vision call via transcribe_image if present, else vision()."""
    fn = getattr(client, "transcribe_image", None)
    if callable(fn):
        return fn(prompt, image_bytes, mime=mime, temperature=temperature,
                  model=model) or ""
    fn = getattr(client, "vision", None)
    if callable(fn):
        return fn(prompt, image_bytes, mime=mime, model=model) or ""
    raise AttributeError("client has no vision transcription method")


def _vision_transcribe(client, prompt, image_bytes, *, mime="image/jpeg",
                       temperature: float = 0.0, on_status=None,
                       deadline: Optional[float] = None,
                       primary_budget: Optional[float] = None) -> str:
    """Transcribe one image with transient-outage retries + model fallbacks.

    Respects the PROVIDER_FAIL_THRESHOLD circuit breaker. Counts elapsed time
    against `primary_budget` (seconds) when set; if exceeded, raises VisionOutage
    so the caller can switch to the backup. Logs one line per attempt.
    Raises ``VisionOutage`` when all options are exhausted.
    """
    # Circuit breaker: skip primary when it's known bad
    if _cb_is_open():
        logger.info("Primary vision circuit breaker open; raising VisionOutage")
        raise VisionOutage("primary circuit breaker open")

    models = [None] + list(config.VISION_FALLBACK_MODELS)  # None = default model
    last_exc = None
    budget_start = time.monotonic()
    for mi, model in enumerate(models):
        for attempt, wait in enumerate([0] + list(config.VISION_RETRY_WAITS)):
            # Deadline check
            elapsed = time.monotonic() - budget_start
            if deadline is not None and time.monotonic() > deadline:
                _cb_record_failure()
                raise VisionOutage("overall deadline exceeded")
            if primary_budget is not None and elapsed >= primary_budget:
                _cb_record_failure()
                raise VisionOutage(f"primary budget {primary_budget}s exhausted after {elapsed:.1f}s")
            if wait:
                capped_wait = min(wait, 25.0)  # never wait more than 25s per backoff step
                if on_status:
                    on_status("The image reading service is busy, retrying…")
                time.sleep(_retry_after(last_exc, capped_wait) if last_exc else capped_wait)
            t0 = time.monotonic()
            try:
                result = _call_one(client, prompt, image_bytes, mime=mime,
                                   temperature=temperature, model=model)
                elapsed_call = time.monotonic() - t0
                logger.info("vision attempt: provider=NVIDIA model=%s strip=? elapsed=%.1fs result=ok",
                            model or config.VISION_MODEL, elapsed_call)
                _cb_record_success()
                return result
            except Exception as e:
                elapsed_call = time.monotonic() - t0
                status_str = getattr(e, "status_code", None) or type(e).__name__
                logger.info("vision attempt: provider=NVIDIA model=%s elapsed=%.1fs result=%s",
                            model or config.VISION_MODEL, elapsed_call, status_str)
                last_exc = e
                if not _is_transient(e):
                    _cb_record_failure()
                    raise
                _cb_record_failure()
        # exhausted retries on this model; try next fallback model
    raise VisionOutage(str(last_exc) if last_exc else "vision unavailable")


_LATEX_MAP = {
    r"\\rightarrow": "→",
    r"\\to": "→",
    r"\\leftarrow": "←",
    r"\\downarrow": "↓",
    r"\\uparrow": "↑",
    r"\\neq": "≠",
    r"\\leq": "≤",
    r"\\geq": "≥",
}


def _clean_latex_symbols(text: str) -> str:
    """Replace inline LaTeX arrows/symbols with readable Unicode."""
    def _repl(match: re.Match) -> str:
        inner = match.group(1).strip()
        for pat, uni in _LATEX_MAP.items():
            inner = re.sub(pat, uni, inner)
        return inner

    text = re.sub(r"\$([^$]+)\$", _repl, text)
    for pat, uni in _LATEX_MAP.items():
        text = re.sub(pat, uni, text)
    return text


def transcribe_notes(image_bytes: bytes, *, client=None, temperature: float = 0.0,
                     shift: int = 0, on_status=None,
                     gemini_consent: bool = False) -> dict:
    """Preprocess, split into strips, transcribe each, join. Returns a dict.

    Enforces NOTES_DEADLINE across all strips and fallbacks. With gemini_consent,
    gives the primary provider VISION_PRIMARY_BUDGET seconds and then moves on.
    Uses the circuit breaker to skip a known-bad primary.
    """
    if client is None or not getattr(client, "available", lambda: False)():
        return {"text": "", "used_fallback": True, "confidence": "",
                "confidence_reason": "",
                "note": "Transcription needs a vision-capable model.", "strips": 0}
    from vision.preprocess import preprocess, split_strips, join_transcripts

    deadline = time.monotonic() + config.NOTES_DEADLINE
    primary_budget = config.VISION_PRIMARY_BUDGET if gemini_consent else None

    clean, mime = preprocess(image_bytes)
    strips = split_strips(clean, shift=shift)
    parts: List[str] = []
    start_ts = time.monotonic()

    for i, s in enumerate(strips):
        if time.monotonic() > deadline:
            break
        if on_status:
            elapsed = int(time.monotonic() - start_ts)
            label = (f"Reading your notes with the main service ({elapsed}s)…"
                     if len(strips) == 1
                     else f"Reading part {i + 1} of {len(strips)} with the main service ({elapsed}s)…")
            on_status(label)
        try:
            parts.append(_vision_transcribe(
                client, _TRANSCRIBE_PROMPT, s, mime=mime, temperature=temperature,
                on_status=on_status, deadline=deadline, primary_budget=primary_budget) or "")
        except VisionOutage:
            # NVIDIA path failed or budget exceeded. Try Gemini if consented.
            if gemini_consent and config.GEMINI_API_KEY:
                if on_status:
                    on_status("Trying the backup service…")
                try:
                    from vision.gemini import transcribe_with_gemini
                    t0 = time.monotonic()
                    text_g = transcribe_with_gemini(
                        image_bytes, _TRANSCRIBE_PROMPT, on_status=on_status)
                    elapsed_g = time.monotonic() - t0
                    logger.info("vision attempt: provider=Gemini elapsed=%.1fs result=ok", elapsed_g)
                    if text_g:
                        text_g = _clean_latex_symbols(text_g)
                        level, reason = transcription_confidence(text_g)
                        return {"text": text_g, "used_fallback": False,
                                "confidence": level, "confidence_reason": reason,
                                "strips": 1, "provider": "gemini"}
                except Exception as eg:
                    logger.warning("Gemini fallback failed: %s", eg)
            # Both paths failed
            outage_msg = VISION_OUTAGE_MESSAGE
            if not gemini_consent:
                outage_msg += (" Ticking 'Allow backup AI service' may help if the "
                               "main service is unavailable.")
            return {"text": join_transcripts(parts), "used_fallback": True,
                    "confidence": "", "confidence_reason": "",
                    "note": outage_msg, "outage": True,
                    "strips": len(strips)}
        except Exception as e:
            logger.warning("strip transcription failed: %s", e)
            parts.append("")

    # Deadline expired after the loop (no VisionOutage thrown for last strip)
    if time.monotonic() > deadline and not any(parts):
        outage_msg = VISION_OUTAGE_MESSAGE
        if not gemini_consent:
            outage_msg += (" Ticking 'Allow backup AI service' may help if the "
                           "main service is unavailable.")
        return {"text": "", "used_fallback": True, "confidence": "",
                "confidence_reason": "", "note": outage_msg, "outage": True,
                "strips": len(strips)}

    text = join_transcripts(parts)
    text = _clean_latex_symbols(text)
    level, reason = transcription_confidence(text)
    return {"text": text, "used_fallback": not text,
            "confidence": level, "confidence_reason": reason,
            "strips": len(strips)}


def _line_similarity(a: str, b: str) -> float:
    aw, bw = set(a.lower().split()), set(b.lower().split())
    if not aw and not bw:
        return 1.0
    if not aw or not bw:
        return 0.0
    return len(aw & bw) / float(len(aw | bw))


def careful_compare(text1: str, text2: str,
                    threshold: float = None) -> List[dict]:
    """Compare two transcripts line by line; mark low-similarity lines uncertain."""
    threshold = config.NOTES_LINE_SIM_THRESHOLD if threshold is None else threshold
    a = (text1 or "").splitlines()
    b = (text2 or "").splitlines()
    out = []
    for i, line in enumerate(a):
        other = b[i] if i < len(b) else ""
        sim = _line_similarity(line, other)
        out.append({"line": line, "similarity": round(sim, 3),
                    "uncertain": sim < threshold})
    return out


# ===========================================================================
# Claims (tolerant JSON parsing).
# ===========================================================================
_CLAIMS_SYSTEM = (
    "Split the student's notes into short factual claims. Return ONLY a JSON "
    f"array of up to {{maxn}} strings. Skip headings, questions, and fragments "
    "containing [?]. Each claim is one short declarative sentence from the notes."
)


def parse_claims_json(text: str, max_claims: int = None) -> List[str]:
    """Parse a JSON array of claim strings, tolerating code fences / stray text."""
    max_claims = config.NOTES_MAX_CLAIMS if max_claims is None else max_claims
    if not text:
        return []
    s = text.strip()
    # Strip ```json ... ``` fences.
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    m = re.search(r"\[.*\]", s, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    out = []
    for x in arr:
        if isinstance(x, str):
            c = x.strip()
        elif isinstance(x, dict):
            c = str(x.get("claim") or x.get("text") or "").strip()
        else:
            continue
        if c and "[?]" not in c:
            out.append(c)
        if len(out) >= max_claims:
            break
    return out


def split_claims(transcript: str, *, client=None) -> List[str]:
    if client is None or not getattr(client, "available", lambda: False)():
        return []
    sys = _CLAIMS_SYSTEM.format(maxn=config.NOTES_MAX_CLAIMS)
    try:
        reply = client.chat(sys, transcript, max_tokens=600)
    except Exception:
        return []
    return parse_claims_json(reply)


# ===========================================================================
# Quote verification + downgrade rules (done IN CODE, never trust the model).
# ===========================================================================
def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def verify_quote(quote: str, passages_text: str) -> bool:
    """True if ``quote`` (<= configured words) appears in the passages text."""
    q = _norm(quote)
    if not q:
        return False
    if len(q.split()) > config.NOTES_QUOTE_MAX_WORDS:
        q = " ".join(q.split()[:config.NOTES_QUOTE_MAX_WORDS])
    return q in _norm(passages_text)


def apply_quote_rules(verdict: str, quote: str, passages_text: str) -> str:
    """Enforce quote rules: unverified Contradicted -> Check this; unverified
    Supported -> Not in sources. Verdicts without quotes pass through."""
    if verdict == CONTRADICTED:
        return CONTRADICTED if verify_quote(quote, passages_text) else CHECK_THIS
    if verdict == SUPPORTED:
        return SUPPORTED if verify_quote(quote, passages_text) else NOT_IN_SOURCES
    return verdict


def claim_confidence(relevance: float, quote_ok: bool) -> str:
    """Per-claim confidence from best relevance + whether the quote verified."""
    if quote_ok and relevance >= 0.5:
        return "High"
    if relevance >= config.RELEVANCE_THRESHOLD and (quote_ok or relevance >= 0.35):
        return "Medium"
    return "Low"


def off_topic(n_matched: int, n_total: int) -> bool:
    """True if too few claims had any passage over the gate (PRD off-topic gate)."""
    if n_total <= 0:
        return True
    return (n_matched / float(n_total)) < config.NOTES_MIN_MATCH_RATIO


# ===========================================================================
# Judging (batched JSON). Pure parser + an orchestrator using the client.
# ===========================================================================
_JUDGE_SYSTEM = (
    "You judge each student's claim ONLY against its own numbered source "
    "excerpts. Return ONLY a JSON array; one object per claim with keys: "
    '"index" (int), "verdict" (Supported|Contradicted|Not in sources), '
    '"quote" (short exact quote from the excerpts, <=25 words, or ""), '
    '"page" (the excerpt page, or ""). Rules: Supported needs an excerpt that '
    "backs the claim with a quote+page. Contradicted needs an excerpt that "
    "states the opposite with a quote+page. If no excerpt is about the claim, "
    'use "Not in sources". Never relate a claim to an off-topic excerpt.'
)


def _parse_judge_json(text: str) -> List[dict]:
    if not text:
        return []
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    out = []
    for x in arr:
        if isinstance(x, dict) and "index" in x:
            out.append(x)
    return out


def _batched(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# ===========================================================================
# Orchestration.
# ===========================================================================
def check_notes(image_bytes: Optional[bytes] = None, *, store=None, client=None,
                k: Optional[int] = None, sources: Optional[List[str]] = None,
                transcription: Optional[str] = None,
                owner_id: Optional[str] = None,
                notebook_id: Optional[str] = None,
                status: Optional[Callable[[str], None]] = None) -> dict:
    """Transcribe (unless ``transcription`` given) then check against sources.

    ``status(msg)`` is an optional progress callback ("Reading part 2 of 4…").
    Returns a dict with transcription, claims (each with verdict/quote/page/
    confidence/citation), report (markdown), summary counts, page_mismatch,
    missing_points, citations, confidence, used_fallback.
    """
    def _status(msg):
        if status:
            try:
                status(msg)
            except Exception:
                pass

    # 1) Transcript.
    if transcription is not None:
        if not transcription.strip():
            return _result("", [], page_mismatch=False, used_fallback=True,
                           confidence="", confidence_reason="",
                           note="Nothing to check yet. Add your notes first.")
        transcript = transcription
        conf, conf_reason, used_fallback = "High", "edited by user", False
    else:
        _status("Reading your notes…")
        t = transcribe_notes(image_bytes, client=client, on_status=status)
        transcript = t["text"]
        conf, conf_reason, used_fallback = (t.get("confidence", "Low"),
                                            t.get("confidence_reason", ""),
                                            t["used_fallback"])
        if used_fallback or not transcript:
            return _result(transcript, [], page_mismatch=False, used_fallback=True,
                           confidence=conf, confidence_reason=conf_reason,
                           note=t.get("note", ""))

    base_conf = (conf, conf_reason)

    if store is None or client is None or not getattr(client, "available", lambda: False)():
        return _result(transcript, [], page_mismatch=False, used_fallback=True,
                       confidence=base_conf[0], confidence_reason=base_conf[1],
                       note="Transcribed, but source comparison is unavailable.")

    # 2) Claims.
    _status("Finding the claims in your notes…")
    claims = split_claims(transcript, client=client)
    if not claims:
        return _result(transcript, [], page_mismatch=False, used_fallback=True,
                       confidence=base_conf[0], confidence_reason=base_conf[1],
                       note="No clear factual claims were found in the notes.")

    # 3) Per-claim retrieval + gate (scoped to owner/notebook/selected sources).
    matched, enriched = 0, []
    for c in claims:
        passages = gate_passages(retrieve(store, c, k=k, sources=sources,
                                          owner_id=owner_id, notebook_id=notebook_id))
        enriched.append({"claim": c, "passages": passages})
        if passages:
            matched += 1

    # 4) Off-topic gate.
    if off_topic(matched, len(claims)):
        return _result(transcript, [], page_mismatch=True, used_fallback=False,
                       confidence=base_conf[0], confidence_reason=base_conf[1])

    # 5) Judge matched claims in batches; unmatched claims are Not in sources.
    to_judge = [(i, e) for i, e in enumerate(enriched) if e["passages"]]
    judged = {}
    n_batches = max(1, (len(to_judge) + config.NOTES_CLAIMS_PER_BATCH - 1)
                    // config.NOTES_CLAIMS_PER_BATCH)
    for bi, batch in enumerate(_batched(to_judge, config.NOTES_CLAIMS_PER_BATCH), 1):
        _status(f"Checking part {bi} of {n_batches}…")
        judged.update(_judge_batch(batch, client))

    # Build one result per claim, preserving the original claim order.
    results: List[dict] = []
    for i, e in enumerate(enriched):
        if e["passages"]:
            results.append(_finalize_claim(i, e, judged.get(i)))
        else:
            results.append({"_order": i, "claim": e["claim"],
                            "verdict": NOT_IN_SOURCES, "quote": "", "page": "",
                            "confidence": "Low", "source_id": "",
                            "source_file": "", "text": ""})
    results.sort(key=lambda r: r.get("_order", 0))

    # 10) Missing points (best-effort).
    _status("Looking for points you missed…")
    missing = _missing_points(enriched, client)

    citations = _collect_citations(enriched)
    return _result(transcript, results, page_mismatch=False, used_fallback=False,
                   confidence=base_conf[0], confidence_reason=base_conf[1],
                   missing_points=missing, citations=citations)


def _judge_batch(batch, client) -> dict:
    """Judge a batch of (index, enriched) items. Returns {index: judgement}."""
    from rag.retriever import format_context

    blocks = []
    for idx, e in batch:
        blocks.append(f"Claim {idx}: {e['claim']}\nExcerpts:\n"
                      f"{format_context(e['passages'])}")
    user = "\n\n".join(blocks) + "\n\nReturn the JSON array now."
    try:
        raw = client.chat(_JUDGE_SYSTEM, user, max_tokens=900)
    except Exception:
        raw = ""
    out = {}
    for obj in _parse_judge_json(raw):
        try:
            out[int(obj["index"])] = obj
        except Exception:
            continue
    return out


def _finalize_claim(order, enriched, judgement) -> dict:
    """Apply quote verification + downgrade rules + confidence to one claim."""
    passages = enriched["passages"]
    ptext = " ".join(p.text for p in passages)
    best_rel = max((p.relevance for p in passages), default=0.0)
    if not judgement:
        verdict, quote, page = NOT_IN_SOURCES, "", ""
    else:
        verdict = str(judgement.get("verdict", NOT_IN_SOURCES)).strip()
        verdict = {"supported": SUPPORTED, "contradicted": CONTRADICTED,
                   "not in sources": NOT_IN_SOURCES}.get(verdict.lower(), NOT_IN_SOURCES)
        quote = str(judgement.get("quote", "") or "")
        page = str(judgement.get("page", "") or "")
    # Verify quote IN CODE; downgrade on failure.
    final = apply_quote_rules(verdict, quote, ptext)
    quote_ok = final in (SUPPORTED, CONTRADICTED) and verify_quote(quote, ptext)
    if final in (NOT_IN_SOURCES, CHECK_THIS):
        quote = "" if final == NOT_IN_SOURCES else quote
    conf = claim_confidence(best_rel, quote_ok)
    # Low confidence must never display as Contradicted.
    if final == CONTRADICTED and conf == "Low":
        final = CHECK_THIS
    # Which source the quote/best passage came from (for the citation viewer).
    src = passages[0]
    return {"_order": order, "claim": enriched["claim"], "verdict": final,
            "quote": quote, "page": page or (src.page if src else ""),
            "confidence": conf, "source_id": getattr(src, "source_id", ""),
            "source_file": getattr(src, "source_file", "?"),
            "text": src.text if src else ""}


_MISSING_SYSTEM = (
    "From the source excerpts, list up to 5 important points on the same topics "
    "that the student's notes do NOT mention. Return ONLY a JSON array of "
    'objects with keys "point" and "page". If none, return [].'
)


def _missing_points(enriched, client) -> List[dict]:
    from rag.retriever import format_context

    passages = []
    for e in enriched:
        passages.extend(e["passages"])
    if not passages:
        return []
    ctx = format_context(passages[:8])
    try:
        raw = client.chat(_MISSING_SYSTEM, ctx, max_tokens=400)
    except Exception:
        return []
    m = re.search(r"\[.*\]", raw or "", re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    out = []
    for x in arr:
        if isinstance(x, dict) and x.get("point"):
            out.append({"point": str(x["point"]), "page": str(x.get("page", ""))})
        if len(out) >= 5:
            break
    return out


def _collect_citations(enriched) -> List[str]:
    seen, out = set(), []
    for e in enriched:
        for p in e["passages"]:
            c = p.citation()
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


_ICON = {SUPPORTED: "✅", CONTRADICTED: "❌", CHECK_THIS: "⚠️",
         NOT_IN_SOURCES: "➖", UNREADABLE: "❓"}


def summarize_counts(claims: List[dict]) -> dict:
    counts = {}
    for c in claims:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    return counts


def render_report(claims: List[dict]) -> str:
    """Markdown report: summary line on top, one row per claim with a badge."""
    if not claims:
        return ""
    counts = summarize_counts(claims)
    summary = " · ".join(f"{_ICON.get(v, '')} {n} {v}" for v, n in counts.items())
    lines = [f"**Summary:** {summary}", ""]
    for c in claims:
        badge = _ICON.get(c["verdict"], "")
        cite = (f" — _{c['quote']}_ (p.{c['page']})"
                if c.get("quote") else (f" (p.{c['page']})" if c.get("page") else ""))
        lines.append(f"{badge} **{c['verdict']}** — {c['claim']}{cite}")
    return "\n\n".join(lines)


def _result(transcript, claims, *, page_mismatch, used_fallback,
            confidence="", confidence_reason="", note="",
            missing_points=None, citations=None) -> dict:
    report = PAGE_MISMATCH if page_mismatch else render_report(claims)
    return {"transcription": transcript, "claims": claims,
            "report": report, "summary": summarize_counts(claims),
            "citations": citations or [], "page_mismatch": page_mismatch,
            "missing_points": missing_points or [],
            "used_fallback": used_fallback, "confidence": confidence,
            "confidence_reason": confidence_reason, "note": note}