"""Paired bootstrap over utterances for the relative change of a corpus-level error rate."""
from __future__ import annotations

import random
from typing import Sequence, Tuple


def paired_bootstrap(base_err: Sequence[float], base_n: Sequence[float], new_err: Sequence[float],
                     new_n: Sequence[float] | None = None, resamples: int = 2000, seed: int = 0,
                     alpha: float = 0.05) -> Tuple[float, float, float]:
    """Relative change new/base - 1 of sum(err)/sum(n) with a (1 - alpha) percentile interval.

    The four sequences are per-utterance error counts and denominators of the same utterances.
    """
    new_n = base_n if new_n is None else new_n
    n = len(base_err)

    def rel(idx):
        b = sum(base_err[i] for i in idx) / max(1e-9, sum(base_n[i] for i in idx))
        a = sum(new_err[i] for i in idx) / max(1e-9, sum(new_n[i] for i in idx))
        return a / b - 1 if b else 0.0

    rng = random.Random(seed)
    d = sorted(rel([rng.randrange(n) for _ in range(n)]) for _ in range(resamples))
    return rel(range(n)), d[int(alpha / 2 * resamples)], d[int((1 - alpha / 2) * resamples)]
