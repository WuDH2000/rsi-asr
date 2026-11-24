"""Listen: flag the words of the model's own hypothesis that are likely wrong.

A word w_i is flagged if its uncertainty s(w_i) = max((1 - c(w_i)) / 0.5, u(w_i) / 0.5) >= 1, where c is the
confidence and u the sampling disagreement (see :mod:`rsi_asr.models.base`). Confidence and disagreement miss
consistent, confident errors, so a word is also flagged if it has at least three letters, is absent from the
domain dictionary and is rare in general English (wordfreq Zipf frequency < 3).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

from ..config import ListenConfig
from ..dictionary import Dictionary
from ..text.words import split_prefix


def uncertainty(word: dict, cfg: ListenConfig) -> float:
    return max((1 - word["conf"]) / cfg.confidence_scale, word["disagreement"] / cfg.disagreement_scale)


@lru_cache(maxsize=None)
def _zipf(word: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


def rare_and_out_of_dictionary(word: str, dictionary: Dictionary, cfg: ListenConfig) -> bool:
    return len(word) >= cfg.oov_min_letters and word not in dictionary.unigrams and _zipf(word) < cfg.oov_zipf


def flag(rows: List[dict], dictionary: Dictionary, cfg: ListenConfig) -> Dict[str, List[int]]:
    """Flagged word indices per utterance (``rows`` are scored records from :mod:`rsi_asr.workers.score`)."""
    out = {}
    for r in rows:
        idx = {i for i, w in enumerate(r["words"]) if uncertainty(w, cfg) >= 1}
        # the frequency heuristic is applied only when the raw output splits into the same words
        if len(split_prefix(r.get("raw", ""))[1].split()) == len(r["words"]):
            idx |= {i for i, w in enumerate(r["words"]) if rare_and_out_of_dictionary(w["w"], dictionary, cfg)}
        out[r["id"]] = sorted(idx)
    return out
