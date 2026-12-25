"""Run the RAG question test set and print a pass rate (PRD 9.1).

Reads ``eval/questions.json``: a list of objects with
    question       : str
    expected       : "answer" | "partial" | "not_covered"
    expected_page  : optional int — if set, that page must appear in the cited
                     sources for an "answer"/"partial" case to pass.

For each question we run the real retrieval + answer pipeline and classify the
result's OBSERVED behaviour, then compare it to ``expected``:

    not_covered : the answer says "not covered" AND shows no sources.
    answer      : a grounded answer with at least one cited source and no
                  "missing" note.
    partial     : a grounded answer that also states what is missing
                  ("Not in your sources: ...").

Usage (project venv, keys in .env for a live run; offline still classifies
not_covered vs grounded):
    python -m eval.run_questions
    python -m eval.run_questions --questions eval/questions.json

This is a calibration tool: tune config.RELEVANCE_THRESHOLD until the pass rate
on your real questions meets the PRD 9.3 targets. Placeholder questions will not
pass — replace them with real ones first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from nvidia_client import NvidiaClient  # noqa: E402
from rag.answer import answer_question  # noqa: E402
from store import make_store  # noqa: E402

VALID = {"answer", "partial", "not_covered"}
_MISSING_MARKER = "not in your sources"


def classify(result) -> str:
    """Map a RAGAnswer onto one of the three expected behaviours."""
    if result.is_not_covered() or not result.citations():
        return "not_covered"
    if _MISSING_MARKER in (result.answer or "").lower():
        return "partial"
    return "answer"


def page_ok(result, expected_page) -> bool:
    """True if expected_page is unset or appears among the cited citations."""
    if expected_page in (None, "", 0):
        return True
    needle = f"p.{expected_page}"
    return any(needle == c.split(" ")[-1] for c in result.citations())


def load_questions(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    cleaned = []
    for i, row in enumerate(data):
        q = (row.get("question") or "").strip()
        exp = (row.get("expected") or "").strip().lower()
        if not q or exp not in VALID:
            print(f"  ! skipping row {i}: needs 'question' and expected in {sorted(VALID)}")
            continue
        cleaned.append({"question": q, "expected": exp,
                        "expected_page": row.get("expected_page")})
    return cleaned


def main() -> int:
    ap = argparse.ArgumentParser(description="StudyMate RAG question eval")
    ap.add_argument("--questions", default=str(Path(_ROOT) / "eval" / "questions.json"))
    # Retrieval is owner/notebook-isolated (Stage 3): eval must target the
    # account + notebook whose material the questions are about.
    ap.add_argument("--owner-id", required=True,
                    help="owner_id (hash) whose notebook to evaluate")
    ap.add_argument("--notebook-id", required=True, help="notebook_id to evaluate")
    args = ap.parse_args()

    path = Path(args.questions)
    if not path.is_file():
        print(f"Questions file not found: {path}")
        return 2

    questions = load_questions(path)
    if not questions:
        print("No valid questions to run. Fill in eval/questions.json first.")
        return 2
    if any("PLACEHOLDER" in q["question"] for q in questions):
        print("NOTE: placeholder questions detected — replace them with real ones.\n")

    client = NvidiaClient()
    store = make_store()
    print(f"Backend: {type(store).__name__} · owner={args.owner_id[:8]}… "
          f"notebook={args.notebook_id[:8]}… · "
          f"AI: {'online' if client.available() else 'offline'}\n")

    passed = 0
    for i, q in enumerate(questions, start=1):
        res = answer_question(store, q["question"], client=client,
                              owner_id=args.owner_id, notebook_id=args.notebook_id)
        observed = classify(res)
        ok = observed == q["expected"] and page_ok(res, q.get("expected_page"))
        passed += int(ok)
        mark = "PASS" if ok else "FAIL"
        extra = "" if page_ok(res, q.get("expected_page")) else " (wrong/missing page)"
        print(f"[{mark}] Q{i}: expected={q['expected']} observed={observed}{extra}")
        print(f"        {q['question']}")

    rate = 100.0 * passed / len(questions)
    print(f"\nPass rate: {passed}/{len(questions)} = {rate:.0f}%")
    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
