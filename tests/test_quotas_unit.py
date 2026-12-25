"""Tests for per-user quotas (notebooks, pages, file size)."""

import quotas


def test_notebook_limit():
    assert quotas.check_new_notebook(0).ok is True
    at_limit = quotas.check_new_notebook(quotas.MAX_NOTEBOOKS)
    assert at_limit.ok is False
    assert "Notebook limit" in at_limit.reason


def test_page_limit_per_user():
    r = quotas.check_new_source(0, quotas.MAX_PAGES_PER_USER, 1)
    assert r.ok is False
    assert "Page limit" in r.reason


def test_source_ok_within_limits():
    # No per-notebook source cap anymore; only the page budget applies.
    assert quotas.check_new_source(999, 0, 10).ok is True


def test_file_size_limit():
    assert quotas.check_file_size(quotas.MAX_FILE_MB + 0.1).ok is False
    assert quotas.check_file_size(0.5).ok is True


def test_summary_line_notebook_count_has_no_limit():
    line = quotas.summary_line(2, 50)
    # Notebook count shown WITHOUT "/limit"; pages shown WITH the limit.
    assert "2 notebooks" in line
    assert f"50/{quotas.MAX_PAGES_PER_USER} pages used" in line
    assert "2/" not in line  # no "/limit" next to the notebook count
