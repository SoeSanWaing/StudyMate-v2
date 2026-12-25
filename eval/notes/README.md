# Handwritten-notes test set (vision model comparison)

Put test pages here to compare vision models with `eval/compare_vision.py`.

## Layout

For each test page, two files with the **same base name**:

```
eval/notes/page01.jpg      # the handwritten-page photo
eval/notes/page01.txt      # its exact typed ground-truth transcript (UTF-8)
```

- Use `.jpg` images and `.txt` ground truth. 5–8 pages from different writers,
  including one messy page, is a good set (PRD 9.2).
- The `.txt` should be what a human reads on the page — plain text, line breaks
  preserved, no corrections.

## Privacy / git

- **Do NOT commit real note images or personal pages.** This folder is for local
  evaluation only; `.gitignore` ignores `*.jpg` here. Keep only sample pages you
  have the right to use.

## Running (owner, with keys)

```
set VISION_MODELS=modelA,modelB
python -m eval.compare_vision
```

Prints average word error rate (WER) and seconds per image for each model.
