"""Look Up: candidate retrieval, re-decoding with the candidates as context, and self-verification.

Retrieval is in :mod:`rsi_asr.dictionary.retrieval`; re-decoding runs the scoring workers with
``use_context`` (see :mod:`rsi_asr.pipeline.loop`). This module decides which edits of the re-decoded
hypothesis are accepted.

Self-verification: the initial word sequence w and the re-decoded sequence w^b are aligned. An edit W -> W'
is accepted only if at least half of the words in W were flagged (for an insertion: it is next to a flagged
word) and every word in W' has uncertainty s < 1 in the re-decoded hypothesis. Pure deletions are not
accepted. If any edit is not local (fewer than half of W flagged), the whole re-decoded hypothesis is rejected.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from ..config import ListenConfig
from ..text.edits import edit_ops, is_local
from .listen import uncertainty


def plausible(initial: Sequence[str], redecoded: Sequence[str]) -> bool:
    """Reject re-decodes that went wrong as a whole: non-Latin script, a word repeated four times in a row, or
    a large change in length."""
    if not redecoded or any(ord(c) > 0x024F for w in redecoded for c in w):
        return False
    n1, n2 = len(initial), len(redecoded)
    if any(redecoded[i] == redecoded[i + 1] == redecoded[i + 2] == redecoded[i + 3] for i in range(n2 - 3)):
        return False
    return 0.5 * n1 <= n2 <= max(2 * n1, n1 + 6)


def verify(initial: dict, redecoded: Optional[dict], flagged: Sequence[int], cfg: ListenConfig) -> Optional[List[str]]:
    """Corrected word sequence, or ``None`` if no correction is accepted.

    initial / redecoded: scored records of the same utterance without / with dictionary context.
    """
    w1 = initial["prediction"].split()
    if redecoded is None:
        return None
    w2 = redecoded["prediction"].split()
    if w2 == w1 or not plausible(w1, w2):
        return None
    ops = edit_ops(w1, w2)
    if not all(is_local(op, flagged) for op in ops):
        return None
    out = list(w1)
    for _, i1, i2, j1, j2 in reversed(ops):
        if j2 > j1 and max(uncertainty(w, cfg) for w in redecoded["words"][j1:j2]) < 1:
            out[i1:i2] = w2[j1:j2]
    return out if out != w1 else None
