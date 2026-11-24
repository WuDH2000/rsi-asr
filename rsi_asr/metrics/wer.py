"""WER and domain-word error rate.

Domain words are the reference words that occur in the domain dictionary and are rare in general English
(wordfreq Zipf frequency < 3.5). Their error rate is the B-WER of Le et al. (2021): substitutions and deletions
of reference domain words plus inserted hypothesis words that are domain words of the utterance, divided by the
number of reference domain words.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import jiwer

from ..dictionary import Dictionary


class DomainWords:
    def __init__(self, dictionary: Dictionary, zipf_below: float = 3.5):
        from wordfreq import zipf_frequency

        self.words = {w for w in dictionary.unigrams if zipf_frequency(w, "en") < zipf_below}

    def of(self, ref_words: Sequence[str]) -> set:
        return {w for w in ref_words if w in self.words}


@dataclass
class UtteranceErrors:
    errors: int            # substitutions + deletions + insertions
    ref_words: int
    domain_errors: int     # B-WER numerator
    domain_words: int      # reference domain-word tokens


def utterance_errors(ref: str, hyp: str, domain: DomainWords | None = None) -> UtteranceErrors:
    """``ref`` and ``hyp`` must already be normalised (space-separated words)."""
    r, h = ref.split(), hyp.split()
    o = jiwer.process_words(" ".join(r) or "<empty>", " ".join(h) or "<empty>")
    err = o.substitutions + o.deletions + o.insertions
    ents = domain.of(r) if domain else set()
    de = dn = 0
    if ents:
        for a in o.alignments[0]:
            if a.type == "insert":
                de += sum(w in ents for w in h[a.hyp_start_idx:a.hyp_end_idx])
                continue
            for k in range(a.ref_start_idx, a.ref_end_idx):
                is_dw = r[k] in ents
                dn += is_dw
                de += is_dw and a.type != "equal"
    return UtteranceErrors(err, len(r), de, dn)


def corpus_rates(rows: List[UtteranceErrors]) -> Dict[str, float]:
    n = sum(x.ref_words for x in rows)
    dn = sum(x.domain_words for x in rows)
    out = {"wer": sum(x.errors for x in rows) / max(1, n), "words": n}
    if dn:
        out.update(domain_word_error=sum(x.domain_errors for x in rows) / dn, domain_words=dn)
    return out
