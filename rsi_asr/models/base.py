"""Backend interface and the per-word scores shared by all backends.

For a greedy hypothesis with tokens y_1..y_T and words w_1..w_N:
  confidence    c(w_i) = min over the tokens of w_i of the maximum posterior at that step;
  disagreement  u(w_i) = fraction of K sampled decodes that do not reproduce w_i at its aligned position.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Callable, List, Sequence

from ..text.words import word_spans


def word_scores(rid: str, tokenizer, ids: Sequence[int], token_conf: Sequence[float], raw: str,
                samples: List[List[str]], strip: Callable[[list], list] = lambda w: w) -> dict:
    """Build the scored-utterance record written by the workers.

    ids / token_conf: generated text tokens of the greedy decode and their maximum posteriors;
    samples: normalised word lists of the K sampled decodes; strip: removes an output-format prefix from a
    word list (Qwen3-ASR's "language english asr text").
    """
    words = strip(word_spans(tokenizer, ids))
    hyp = [w for w, _ in words]
    miss = [0] * len(hyp)
    for s in samples:
        for tag, a1, a2, _, _ in SequenceMatcher(None, hyp, s, autojunk=False).get_opcodes():
            if tag != "equal":
                for j in range(a1, a2):
                    miss[j] += 1
    k = len(samples)
    out_words = []
    for j, (w, toks) in enumerate(words):
        cs = [token_conf[t] for t in toks if t < len(token_conf)]
        out_words.append({"w": w, "conf": round(min(cs), 4) if cs else 0.0,
                          "disagreement": miss[j] / k if k else 0.0})
    return {"id": rid, "prediction": " ".join(hyp), "raw": raw, "samples": [" ".join(s) for s in samples],
            "words": out_words}


class ASRBackend:
    """Decode a batch; ``context`` is a list of dictionary candidates per utterance (or None)."""

    def score_batch(self, rows: List[dict], num_samples: int, temperature: float, top_p: float,
                    use_context: bool) -> List[dict]:
        raise NotImplementedError

    @property
    def batch_size(self) -> int:
        raise NotImplementedError

    def context_batch_size(self) -> int:
        """Batch size when decoding with context (Whisper's prompt is shared by a batch, so it uses 1)."""
        return self.batch_size
