"""Per-user / per-notebook quotas (PRD 6.2 N3, 8.4).

Starting values from PRD 8.4 ("to be tuned"), all overridable by env so they can
be changed without a code edit. Pure functions so they are trivially testable;
the data-access layer supplies the current counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import config

# Limits as settings — env vars / Streamlit secrets, with these defaults.
MAX_NOTEBOOKS = int(config._get("MAX_NOTEBOOKS", "50"))
MAX_PAGES_PER_USER = int(config._get("MAX_PAGES_PER_USER", "1000"))
MAX_FILE_MB = float(config._get("MAX_FILE_MB", "15"))


@dataclass(frozen=True)
class QuotaCheck:
    ok: bool
    reason: str = ""


def check_new_notebook(current_notebooks: int) -> QuotaCheck:
    if current_notebooks >= MAX_NOTEBOOKS:
        return QuotaCheck(False, f"Notebook limit reached "
                                 f"({MAX_NOTEBOOKS} per account).")
    return QuotaCheck(True)


def check_new_source(current_sources_in_notebook: int,
                     current_pages_for_user: int, new_pages: int) -> QuotaCheck:
    # Per-notebook source count is no longer capped; enforce the per-user page
    # budget (current_sources_in_notebook kept for signature compatibility).
    if current_pages_for_user + max(0, new_pages) > MAX_PAGES_PER_USER:
        remaining = max(0, MAX_PAGES_PER_USER - current_pages_for_user)
        return QuotaCheck(False, f"Page limit reached "
                                 f"({MAX_PAGES_PER_USER} pages per account; "
                                 f"{remaining} left).")
    return QuotaCheck(True)


def check_file_size(size_mb: float) -> QuotaCheck:
    if size_mb > MAX_FILE_MB:
        return QuotaCheck(False, f"File too large ({size_mb:.1f} MB; "
                                 f"max {MAX_FILE_MB:.0f} MB).")
    return QuotaCheck(True)


def summary_line(notebooks: int, pages: int) -> str:
    """One-line quota summary: notebook COUNT (no /limit) + pages X/limit."""
    noun = "notebook" if notebooks == 1 else "notebooks"
    return f"{notebooks} {noun} · {pages}/{MAX_PAGES_PER_USER} pages used"
