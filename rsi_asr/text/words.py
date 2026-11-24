"""Mapping between generated tokens, the raw output string and normalised words."""
from __future__ import annotations

import unicodedata
from typing import List, Sequence, Tuple

QWEN_TEXT_TAG = "<asr_text>"


def word_spans(tokenizer, ids: Sequence[int]) -> List[Tuple[str, List[int]]]:
    """Normalised words of a generated token sequence with the indices of the tokens each word spans.

    Normalisation is the same as :func:`rsi_asr.text.basic_norm`, applied character by character so that
    every character keeps the index of the token it came from.
    """
    pieces, prev = [], ""
    for n in range(len(ids)):
        cur = tokenizer.decode(ids[: n + 1], skip_special_tokens=True)
        pieces.append(cur[len(prev):])
        prev = cur
    char_tok = []
    for n, piece in enumerate(pieces):
        char_tok += [n] * len(piece)
    normed = []
    for ch in "".join(pieces):
        c = unicodedata.normalize("NFKC", ch).lower()
        normed.append(c if len(c) == 1 and (unicodedata.category(c)[0] in "LMN" or c == " ") else " ")
    words, cur, toks = [], "", set()
    for i, ch in enumerate(normed):
        if ch == " ":
            if cur:
                words.append((cur, sorted(toks)))
            cur, toks = "", set()
        else:
            cur += ch
            if i < len(char_tok):
                toks.add(char_tok[i])
    if cur:
        words.append((cur, sorted(toks)))
    return words


def split_prefix(raw: str) -> Tuple[str, str]:
    """Split a raw model output into its format prefix and the transcript body.

    Qwen3-ASR writes ``language English<asr_text>Body``; other models have no prefix.
    """
    k = raw.find(QWEN_TEXT_TAG)
    if k >= 0:
        return raw[: k + len(QWEN_TEXT_TAG)], raw[k + len(QWEN_TEXT_TAG):].strip()
    return "", raw.strip()


def strip_prefix_words(words: list) -> list:
    """Drop the normalised Qwen3-ASR prefix ("language english asr text") from a word list.

    ``words`` may contain strings or (word, token indices) pairs.
    """
    w = [x[0] if isinstance(x, tuple) else x for x in words]
    if w[:1] == ["language"] and "asr" in w[:5] and "text" in w[:6]:
        return words[w.index("text") + 1:]
    return words
