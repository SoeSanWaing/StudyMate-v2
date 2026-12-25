"""Gemini vision provider — Google AI Studio free tier (Part 2).

Two endpoints, both with plain `requests` (no SDK):

  Model listing: GET https://generativelanguage.googleapis.com/v1beta/models
    Header: x-goog-api-key: <key>, params: pageSize=200

  Generation: POST https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
    Header: Authorization: Bearer <key>
    Body: OpenAI-format JSON (messages with text + image_url parts)
    Model names WITHOUT a "models/" prefix

The OpenAI-compat path was verified against a live key.

UNVERIFIED — check on first deploy:
  - Whether "gemini-3.5-flash-lite" / "gemini-3.1-flash-lite" appear in the
    model list by those exact names (probe falls back automatically).
  - Whether per-day 429 bodies contain "day"/"daily" text.
  - Whether "robotics" and "latest" strings appear in model names to skip.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Dict, List, Optional

import config

logger = logging.getLogger("studymate")

# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
_SKIP_WORDS = ("image", "tts", "live", "audio", "embedding", "transcribe",
               "omni", "lyria", "robotics", "latest")


def _parse_model_list(raw: str) -> List[str]:
    """Parse a comma-separated model list, strip whitespace and "models/" prefix."""
    out = []
    for m in raw.split(","):
        m = m.strip().lstrip().removeprefix("models/")
        if m:
            out.append(m)
    return out


def _configured_vision_models() -> List[str]:
    """Return ordered list of vision model names from config."""
    # Accept plural list first, then fall back to singular.
    plural = getattr(config, "GEMINI_VISION_MODELS", None)
    if plural:
        return plural  # already a list (set by config.py)
    single = getattr(config, "GEMINI_VISION_MODEL", "")
    if single:
        return [single.removeprefix("models/")]
    return ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]


# ---------------------------------------------------------------------------
# Rate limiting + per-model daily quota state
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_last_gemini_call_ts: float = 0.0
_global_daily_calls: int = 0
_provider_disabled: bool = False
_probe_ts: float = 0.0
_active_models: List[str] = []          # probed, available models in preference order

# Per-model daily-quota state: model_name -> disabled_until (monotonic ts)
_model_down_until: Dict[str, float] = {}


def _gemini_rpm_interval() -> float:
    return 60.0 / max(1, config.GEMINI_RPM)


def _midnight_pacific_ts() -> float:
    try:
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/Los_Angeles")
        now = datetime.now(tz)
        midnight = datetime(now.year, now.month, now.day, tzinfo=tz) + timedelta(days=1)
        return midnight.timestamp()
    except Exception:
        return (time.time() // 86400 + 1) * 86400 + 8 * 3600


def _throttle_gemini() -> None:
    global _last_gemini_call_ts
    with _lock:
        wait = min(_gemini_rpm_interval() - (time.monotonic() - _last_gemini_call_ts), 30.0)
        if wait > 0:
            time.sleep(wait)
        _last_gemini_call_ts = time.monotonic()


# ---------------------------------------------------------------------------
# Model probe
# ---------------------------------------------------------------------------
_NATIVE_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _probe_models(key: str) -> List[str]:
    """List available models and return an ordered list to use.

    Uses GET /v1beta/models with x-goog-api-key header and pageSize=200.
    Returns an empty list if the probe fails.
    """
    import requests

    url = f"{_NATIVE_API_BASE}/models"
    try:
        r = requests.get(url, headers={"x-goog-api-key": key},
                         params={"pageSize": 200}, timeout=15)
        if r.status_code != 200:
            logger.warning("Gemini model list returned %s: %s",
                           r.status_code, r.text[:300])
            return []
        api_models = r.json().get("models") or []
    except Exception as e:
        logger.warning("Gemini model probe failed: %s", e)
        return []

    # Build a set of names that exist and support generateContent.
    available = {}
    for m in api_models:
        name = m.get("name", "").removeprefix("models/")
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" in methods:
            available[name] = m

    # Keep configured models that exist.
    wanted = _configured_vision_models()
    result = [m for m in wanted if m in available]

    if not result:
        # Fallback: any flash/flash-lite model (not utility/media variants).
        candidates = []
        for name in available:
            low = name.lower()
            if "flash" in low and not any(w in low for w in _SKIP_WORDS):
                candidates.append(name)
        # Prefer flash-lite, then flash.
        candidates.sort(key=lambda n: (0 if "flash-lite" in n else 1, n))
        result = candidates

    logger.info("Gemini active models: %s", result)
    return result


def ensure_provider_ready(key: str) -> bool:
    """Probe models at most once an hour. Returns True if any model is usable."""
    global _provider_disabled, _probe_ts, _active_models

    if _provider_disabled:
        return False

    with _lock:
        if time.time() - _probe_ts < 3600 and _active_models:
            return True

    models = _probe_models(key)
    with _lock:
        _probe_ts = time.time()
        if models:
            _active_models = models
            _provider_disabled = False
            return True
        else:
            _provider_disabled = True
            return False


def _refresh_models(key: str) -> None:
    """Force a re-probe (called on 404)."""
    global _probe_ts
    with _lock:
        _probe_ts = 0.0
    ensure_provider_ready(key)


# ---------------------------------------------------------------------------
# HTTP call (OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------
_OPENAI_COMPAT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def _call_gemini_compat(image_bytes: bytes, prompt: str, key: str,
                        model: str, mime: str = "image/jpeg") -> str:
    """POST to the OpenAI-compatible generateContent endpoint.

    Sends the full image (no strip splitting). The API key goes in the
    Authorization header as "Bearer KEY" for the OpenAI-compat path.
    """
    import requests

    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
        "max_tokens": 2048,
    }
    url = f"{_OPENAI_COMPAT_BASE}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    r = requests.post(url, json=payload, headers=headers,
                      timeout=(config.VISION_CONNECT_TIMEOUT,
                               config.VISION_READ_TIMEOUT))
    if r.status_code == 200:
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:
            raise RuntimeError(f"Unexpected Gemini response shape: {e}") from e

    # On any error: log status + first 300 chars of body (never keys/headers).
    body = ""
    try:
        body = r.text[:300]
    except Exception:
        pass
    logger.warning("Gemini HTTP %s for model %s: %s", r.status_code, model, body)

    if r.status_code == 404:
        # Model may no longer exist; signal to refresh and try next.
        raise _GeminiModelNotFound(f"404 for model {model}: {body}")

    if r.status_code == 429:
        body_low = body.lower()
        # quota of 0 → skip model immediately
        if "quota" in body_low and " 0" in body_low:
            raise _GeminiModelDown(f"quota=0 for {model}: {body}")
        if "day" in body_low or "daily" in body_low or "per day" in body_low:
            raise GeminiDailyQuotaError(f"daily quota for {model}: {body}")
        # Per-minute quota
        from vision.notes import VisionOutage as _VO
        raise _VO(f"Gemini 429 per-minute model={model}: {body}")

    r.raise_for_status()
    return ""


class GeminiDailyQuotaError(Exception):
    """Daily quota exhausted for a specific model."""
    def __init__(self, msg: str, model: str = ""):
        super().__init__(msg)
        self.model = model


class _GeminiModelNotFound(Exception):
    """404 — model not in the available list."""


class _GeminiModelDown(Exception):
    """Model marked down (quota=0 or other per-model failure)."""


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def transcribe_with_gemini(image_bytes: bytes, prompt: str, *,
                           on_status=None) -> str:
    """Transcribe ``image_bytes`` through the Gemini OpenAI-compat endpoint.

    Tries GEMINI_VISION_MODELS in order. Per-model daily 429 marks only that
    model down (until midnight Pacific) and continues to the next. Per-minute
    429 waits and retries once. 404 refreshes the model list and tries next.
    Raises ``VisionOutage`` if all models fail.
    """
    global _global_daily_calls, _provider_disabled

    key = config.GEMINI_API_KEY
    if not key:
        from vision.notes import VisionOutage as _VO
        raise _VO("GEMINI_API_KEY not set")

    if not ensure_provider_ready(key):
        from vision.notes import VisionOutage as _VO
        raise _VO("Gemini provider unavailable")

    # Budget check.
    with _lock:
        if _global_daily_calls >= config.GEMINI_DAILY_BUDGET:
            _provider_disabled = True
            from vision.notes import VisionOutage as _VO
            raise _VO("Gemini daily budget exhausted")

    from vision.preprocess import preprocess

    clean, mime = preprocess(image_bytes)   # rotate/contrast/cap; full image

    with _lock:
        models_to_try = [m for m in _active_models
                         if time.time() >= _model_down_until.get(m, 0)]

    if not models_to_try:
        from vision.notes import VisionOutage as _VO
        raise _VO("All Gemini models are on cooldown")

    _404_refreshed = False
    last_exc: Optional[Exception] = None

    for model in models_to_try:
        for attempt in range(2):   # initial call + one per-minute retry
            _throttle_gemini()
            t0 = time.monotonic()
            try:
                result = _call_gemini_compat(clean, prompt, key, model, mime)
                with _lock:
                    _global_daily_calls += 1
                elapsed = time.monotonic() - t0
                logger.info("vision attempt: provider=Gemini model=%s elapsed=%.1fs result=ok",
                            model, elapsed)
                return result
            except _GeminiModelNotFound:
                elapsed = time.monotonic() - t0
                logger.info("vision attempt: provider=Gemini model=%s elapsed=%.1fs result=404",
                            model, elapsed)
                if not _404_refreshed:
                    _404_refreshed = True
                    _refresh_models(key)
                break   # move to next model
            except _GeminiModelDown as e:
                logger.info("vision attempt: provider=Gemini model=%s result=model_down", model)
                # Mark this model down, move to next.
                with _lock:
                    _model_down_until[model] = _midnight_pacific_ts()
                last_exc = e
                break
            except GeminiDailyQuotaError as e:
                elapsed = time.monotonic() - t0
                logger.info("vision attempt: provider=Gemini model=%s elapsed=%.1fs result=daily_quota",
                            model, elapsed)
                with _lock:
                    _model_down_until[model] = _midnight_pacific_ts()
                last_exc = e
                break   # try next model
            except Exception as e:
                elapsed = time.monotonic() - t0
                status_str = getattr(e, "status_code", None) or type(e).__name__
                logger.info("vision attempt: provider=Gemini model=%s elapsed=%.1fs result=%s",
                            model, elapsed, status_str)
                last_exc = e
                if attempt == 0 and _is_transient_gemini(e):
                    wait = min(_retry_after_gemini(e, 60), 120.0)
                    if on_status:
                        on_status("Backup AI service busy, retrying…")
                    time.sleep(wait)
                    continue
                break   # non-transient or second attempt failed

    # All models failed — if every model is marked down, disable the provider.
    with _lock:
        all_down = all(time.time() < _model_down_until.get(m, 0) for m in _active_models)
        if all_down:
            _provider_disabled = True

    from vision.notes import VisionOutage as _VO
    raise _VO(str(last_exc) if last_exc else "all Gemini models exhausted")


def _is_transient_gemini(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if code in (429, 500, 502, 503, 504):
        return True
    t = str(exc).lower()
    return any(x in t for x in ("429", "502", "503", "quota", "temporarily"))


def _retry_after_gemini(exc: Exception, default: float) -> float:
    for attr in ("response", "headers"):
        obj = getattr(exc, attr, None)
        hdrs = getattr(obj, "headers", obj) if obj is not None else None
        if hdrs:
            try:
                ra = hdrs.get("Retry-After")
                if ra is not None:
                    return min(float(ra), 120.0)
            except Exception:
                pass
    return default
