"""Learn: pseudo-labels with loss masks.

The pseudo-label is the model's own raw output (format prefix, casing, punctuation) with the accepted
corrections applied, so training does not change the model's writing style. Flagged words that were not
corrected are masked from the loss. Fine-tuning itself is in :mod:`rsi_asr.training`.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from ..text.edits import apply_to_raw, mask_spans, unchanged_positions
from ..text.normalize import basic_norm
from ..text.words import split_prefix


def apply_correction(initial: dict, corrected: Optional[List[str]], flagged: Sequence[int]):
    """Transfer the corrected words onto the raw output.

    Returns (prefix, body, words, changed): the format prefix and corrected transcript body of the raw
    output, its normalised words and whether a correction was applied.
    """
    prefix, body = split_prefix(initial.get("raw", ""))
    w1 = initial["prediction"].split()
    if corrected and corrected != w1:
        new_body = apply_to_raw(body, w1, corrected, flagged)
        if new_body is not None:
            words = basic_norm(new_body).split()
            return prefix, new_body, words, words != w1
    return prefix, body, w1, False


def pseudo_label(initial: dict, corrected: Optional[List[str]], flagged: Sequence[int]) -> Optional[dict]:
    """Training row for one utterance, or ``None`` if the hypothesis is empty.

    The row has the training target ``text`` (prefix + corrected body), ``mask_spans`` (character spans of
    flagged, uncorrected words) and ``changed`` (an accepted correction was applied).
    """
    if not initial["prediction"].strip():
        return None
    prefix, body, words, changed = apply_correction(initial, corrected, flagged)
    keep = unchanged_positions(initial["prediction"].split(), words)
    masked = [keep[i] for i in flagged if i in keep]
    spans = mask_spans(prefix, body, len(words), masked)
    return {"text": prefix + body, "mask_spans": spans or [], "changed": changed,
            "mask_failed": bool(masked) and spans is None}
