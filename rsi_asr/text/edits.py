"""Word-level edits between two hypotheses and their transfer to the model's raw output string."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Sequence, Tuple

from .normalize import basic_norm


def edit_ops(old: Sequence[str], new: Sequence[str]) -> List[Tuple[str, int, int, int, int]]:
    """Non-equal opcodes (tag, i1, i2, j1, j2) turning word list ``old`` into ``new``."""
    return [o for o in SequenceMatcher(None, list(old), list(new), autojunk=False).get_opcodes() if o[0] != "equal"]


def is_local(op: Tuple[str, int, int, int, int], flagged: Iterable[int]) -> bool:
    """An edit is local if at least half of the replaced words are flagged, or, for an insertion, if it is
    next to a flagged word."""
    flagged = set(flagged)
    _, i1, i2, _, _ = op
    if i2 > i1:
        return 2 * sum(1 for i in range(i1, i2) if i in flagged) >= i2 - i1
    return (i1 - 1) in flagged or i1 in flagged


def unchanged_positions(old: Sequence[str], new: Sequence[str]) -> dict:
    """Map index in ``old`` -> index in ``new`` for the words kept unchanged."""
    out = {}
    for tag, i1, i2, j1, _ in SequenceMatcher(None, list(old), list(new), autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k] = j1 + k
    return out


def apply_to_raw(body: str, old: Sequence[str], new: Sequence[str], flagged: Iterable[int]) -> Optional[str]:
    """Apply the word edits ``old -> new`` to the cased and punctuated transcript ``body``.

    ``old`` must be the normalised words of ``body``. Corrected words are written in title case and keep the
    trailing punctuation of the words they replace, so the rest of the transcript keeps the model's own
    writing style. Returns ``None`` if the words cannot be mapped onto ``body`` or if an edit is not local.
    """
    toks = body.split(" ")
    word_tok = []
    for ti, t in enumerate(toks):
        word_tok += [ti] * len(basic_norm(t).split())
    if len(word_tok) != len(old):
        return None
    ops = edit_ops(old, new)
    if not ops:
        return body
    if not all(is_local(op, flagged) for op in ops):
        return None
    out = list(toks)
    for _, i1, i2, j1, j2 in reversed(ops):
        repl = " ".join(w.title() for w in new[j1:j2])
        if i2 > i1:
            t1, t2 = word_tok[i1], word_tok[i2 - 1]
            last = toks[t2]
            tail = ""
            if last and not last[-1].isalnum():
                tail = "".join(c for c in reversed(last) if not c.isalnum())[::-1]
            out[t1:t2 + 1] = [repl + tail] if repl else []
        else:
            at = word_tok[i1] if i1 < len(word_tok) else len(toks)
            out[at:at] = [repl]
    return " ".join(t for t in out if t)


def mask_spans(prefix: str, body: str, n_words: int, masked: Iterable[int]) -> Optional[List[List[int]]]:
    """Character spans in ``prefix + body`` of the normalised words with indices ``masked``.

    Returns ``None`` if ``body`` does not have ``n_words`` normalised words.
    """
    spans, pos = [], len(prefix)
    for tok in body.split(" "):
        spans += [(pos, pos + len(tok))] * len(basic_norm(tok).split())
        pos += len(tok) + 1
    if len(spans) != n_words:
        return None
    return [list(spans[i]) for i in sorted(set(masked)) if i < len(spans)]
