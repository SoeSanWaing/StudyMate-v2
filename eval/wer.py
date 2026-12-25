"""Word error rate via a simple edit distance (no new dependency)."""

from __future__ import annotations

from typing import List


def _tokens(s: str) -> List[str]:
    return (s or "").lower().split()


def edit_distance(a: List[str], b: List[str]) -> int:
    """Levenshtein distance over token lists (insert/delete/substitute = 1)."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = edit_distance(words) / max(1, #reference_words)."""
    ref, hyp = _tokens(reference), _tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / float(len(ref))
