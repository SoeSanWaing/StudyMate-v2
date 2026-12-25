"""Login + identity for StudyMate v2 (PRD 6.1, 6.8).

Login uses Streamlit's ``st.login`` (OpenID Connect) with Google and Microsoft.
The user's stable identity key, ``owner_id``, is a SHA-256 hash of the provider
issuer + subject ID taken from the VERIFIED server-side session (``st.user``).
Email is deliberately NOT used as the key (A2): emails can change or be
unverified, and hashing issuer+subject avoids account takeover.

Everything here is pure/testable except the thin Streamlit wrappers, which are
guarded so importing this module never requires a running Streamlit session.
"""

from __future__ import annotations

import hashlib
from typing import Optional

# Shown at sign-in (PRD D1). Kept short and plain.
PRIVACY_NOTICE = (
    "By signing in you agree that StudyMate stores your notebooks, uploaded "
    "files, chats and notes in a private account (Supabase). Your text and "
    "images are sent to third-party AI services (NVIDIA, and Pinecone for "
    "search) to generate answers. We keep only your login ID and email — no "
    "student ID or other identifiers. You can delete any source, notebook, or "
    "your whole account at any time."
)


def owner_id_from_identity(issuer: Optional[str], subject: Optional[str]) -> str:
    """Return the stable owner_id hash for an OIDC (issuer, subject) pair.

    Raises ValueError if either part is missing — we must never fall back to a
    guessable or empty key.
    """
    if not issuer or not subject:
        raise ValueError("owner_id needs both issuer and subject from the login")
    digest = hashlib.sha256(f"{issuer}|{subject}".encode("utf-8")).hexdigest()
    return digest


def _extract_issuer_subject(user) -> tuple[Optional[str], Optional[str]]:
    """Pull (issuer, subject) from an st.user-like object/mapping.

    st.user exposes OIDC claims; the issuer is ``iss`` and the subject is
    ``sub``. We read them defensively so a missing claim yields None.
    """
    def _get(key):
        try:
            if hasattr(user, "get"):
                return user.get(key)
            return getattr(user, key, None)
        except Exception:
            return None

    return _get("iss"), _get("sub")


def derive_owner_id(user) -> Optional[str]:
    """owner_id for an st.user-like object, or None if not enough info."""
    issuer, subject = _extract_issuer_subject(user)
    try:
        return owner_id_from_identity(issuer, subject)
    except ValueError:
        return None


def provider_name(user) -> str:
    """Best-effort human provider label from the issuer claim.

    owner_id stays provider-agnostic (SHA-256 of issuer|subject); this label is
    only stored in profiles.provider. Google is the only configured provider.
    """
    issuer, _ = _extract_issuer_subject(user)
    iss = (issuer or "").lower()
    if "google" in iss:
        return "google"
    return "oidc"


# ---------------------------------------------------------------------------
# Thin Streamlit wrappers (import-safe; only touch st at call time).
# ---------------------------------------------------------------------------
def auth_enabled() -> bool:
    """True only when OIDC login is actually configured (an [auth] secret set).

    Lets the app run locally without OAuth: when no [auth] block exists we skip
    the login gate (single-user dev) instead of crashing on st.login.
    """
    try:
        import streamlit as st

        return "auth" in st.secrets
    except Exception:
        return False


def is_logged_in() -> bool:
    try:
        import streamlit as st

        return bool(getattr(st, "user", None) and st.user.is_logged_in)
    except Exception:
        return False


def current_owner_id() -> Optional[str]:
    """owner_id for the logged-in user, taken from the server session (A2)."""
    try:
        import streamlit as st

        if not is_logged_in():
            return None
        return derive_owner_id(st.user)
    except Exception:
        return None


def current_email() -> Optional[str]:
    try:
        import streamlit as st

        if not is_logged_in():
            return None
        u = st.user
        return (u.get("email") if hasattr(u, "get") else getattr(u, "email", None))
    except Exception:
        return None
