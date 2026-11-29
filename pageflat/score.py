"""Content-recall scoring: did the crop keep the words the photograph contained?

The two proxies used earlier are both broken in ways that cannot be tuned away:

- the **band** scores the paper-likeness of the frame's border strips, so a page whose design
  prints to the edge reads as background;
- **cut** counts text lines within a few pixels of the frame, so a full-bleed page reads as
  content loss even when every word is present.

Both confuse *appearance* with *content*. This module measures content directly: take the
loosest warp as the reference (it contains everything the photograph held), OCR it, OCR the
candidate, and compute how much of the reference's word set survived. A crop that loses a
column drops; a crop that keeps a full-bleed design does not.
"""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[0-9a-záéíóúñü]+", re.IGNORECASE)


def words(text: str) -> Counter:
    """Bag of lower-cased word tokens, OCR punctuation discarded."""
    return Counter(w.lower() for w in _WORD.findall(text or ""))


def recall(reference, candidate) -> float:
    """Fraction of the reference word bag that the candidate also contains.

    Counted with multiplicity, so a reference that says `OFERTAS` three times and a
    candidate that says it twice scores 2/3 for that token -- losing one occurrence of a
    repeated word is a real loss, just a smaller one than losing a unique one.
    """
    ref = reference if isinstance(reference, Counter) else words(reference)
    cand = candidate if isinstance(candidate, Counter) else words(candidate)
    total = sum(ref.values())
    if total == 0:
        return 1.0
    kept = sum(min(n, cand[w]) for w, n in ref.items())
    return kept / total


def score_page(reference_image, candidate_image, ocr) -> dict:
    """Recall plus the raw counts, for one page.

    `ocr` is a callable image -> (text, n_words) so this module stays independent of the
    OCR engine the pipeline happens to use.
    """
    ref_text = ocr(reference_image)[0]
    cand_text = ocr(candidate_image)[0]
    ref, cand = words(ref_text), words(cand_text)
    return {
        "recall": round(recall(ref, cand), 4),
        "ref_words": sum(ref.values()),
        "out_words": sum(cand.values()),
        "lost": max(0, sum(ref.values()) - sum(min(n, cand[w]) for w, n in ref.items())),
    }


def normalise_for_ocr(image, target_line_height: int = 32, max_side: int = 4000):
    """Rescale so the median text-line height is `target_line_height` pixels.

    Measured on this corpus, OCR word recall between the same page and a 3 % resize of
    itself is 0.49 -- half the tokens change, with no content lost anywhere. Tesseract's
    line and word segmentation is scale-sensitive, so any comparison between two renders
    of different sizes is dominated by that rather than by content. Normalising the input
    scale makes the comparison mean what it looks like it means.
    """
    import cv2
    import numpy as np
    from .charlines import detect_lines

    h, w = image.shape[:2]
    heights = [max(b[3] for b in line.boxes) for line in detect_lines(image)
               if len(line.boxes) >= 2]
    if not heights:
        return image
    median = float(np.median(heights))
    if median <= 1:
        return image
    scale = target_line_height / median
    scale = min(scale, max_side / max(h, w))
    if 0.9 < scale < 1.1:
        return image
    return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
