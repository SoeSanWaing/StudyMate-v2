"""Compare vision models on handwritten-notes transcription (PRD 9.2).

Reads eval/notes/*.jpg with matching *.txt ground truth, runs each model in the
VISION_MODELS env list, prints average word error rate (WER) and seconds per
image per model. Uses the project's transcription path (preprocess + strips +
join) so results reflect the real pipeline.

Run (owner, venv, keys in .env):
    set VISION_MODELS=nvidia/nemotron-3-nano-omni-30b-a3b-reasoning,meta/llama-3.2-90b-vision-instruct
    python -m eval.compare_vision

Do NOT commit note images (privacy). See eval/notes/README.md.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from eval.wer import word_error_rate  # noqa: E402
from nvidia_client import NvidiaClient  # noqa: E402
from vision.notes import transcribe_notes  # noqa: E402

NOTES_DIR = Path(_ROOT) / "eval" / "notes"


def _pairs():
    pairs = []
    for jpg in sorted(NOTES_DIR.glob("*.jpg")):
        txt = jpg.with_suffix(".txt")
        if txt.is_file():
            pairs.append((jpg, txt))
    return pairs


def main() -> int:
    models = config.VISION_MODELS
    if not models:
        print("Set VISION_MODELS (comma-separated) to the models to compare.")
        return 2
    pairs = _pairs()
    if not pairs:
        print(f"No eval/notes/*.jpg with matching *.txt found in {NOTES_DIR}.")
        return 2

    client = NvidiaClient()
    if not client.available():
        print("NVIDIA client unavailable (set NVIDIA_API_KEY).")
        return 2

    print(f"{len(pairs)} image(s), {len(models)} model(s)\n")
    for model in models:
        os.environ["VISION_MODEL"] = model  # transcribe_notes reads VISION_MODEL
        import importlib
        importlib.reload(config)
        total_wer, total_t = 0.0, 0.0
        for jpg, txt in pairs:
            ref = txt.read_text(encoding="utf-8")
            t0 = time.time()
            out = transcribe_notes(jpg.read_bytes(), client=client)
            total_t += time.time() - t0
            total_wer += word_error_rate(ref, out.get("text", ""))
        n = len(pairs)
        print(f"{model}\n  avg WER: {total_wer / n:.3f}  "
              f"avg sec/image: {total_t / n:.1f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
