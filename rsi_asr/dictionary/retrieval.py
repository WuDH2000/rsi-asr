"""Candidate retrieval: dictionary entries that are close to a flagged word in pronunciation AND spelling.

For a flagged word w_i, every sequence v of 1-3 consecutive hypothesis words containing w_i is compared with
every entry e: sim(e, v) = min(r_phon(e, v), r_spell(e, v)), with r = normalised edit similarity (0-100) of the
eSpeak phone strings and of the spellings. An entry qualifies if r_phon >= ``phone_threshold`` and
r_spell >= ``spell_threshold``; an entry identical to v is excluded. The top ``per_word`` entries per flagged
word are kept, at most ``per_utterance`` per utterance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .dictionary import Dictionary
from .phonemes import Phonemizer


def windows_around(words: Sequence[str], i: int, max_n: int = 3) -> List[str]:
    """All sequences of 1..max_n consecutive words that contain word i."""
    out = []
    for n in range(1, max_n + 1):
        for s in range(max(0, i - n + 1), min(i, len(words) - n) + 1):
            out.append(" ".join(words[s:s + n]))
    return list(dict.fromkeys(out))


class Retriever:
    def __init__(self, dictionary: Dictionary, cache_path=None, phone_threshold: float = 55,
                 spell_threshold: float = 40, per_word: int = 8, per_utterance: int = 15, voice: str = "en-us"):
        self.dic = dictionary
        self.phone_threshold, self.spell_threshold = phone_threshold, spell_threshold
        self.per_word, self.per_utterance = per_word, per_utterance
        key = hashlib.sha1("\n".join(dictionary.entries).encode()).hexdigest()
        cache = Path(cache_path) if cache_path else None
        if cache and cache.is_file() and json.loads(cache.read_text()).get("key") == key:
            c = json.loads(cache.read_text())
            self.g2p = Phonemizer(voice, c["codes"])
            self.entry_phones = c["phones"]
        else:
            self.g2p = Phonemizer(voice)
            self.entry_phones = self.g2p.encode(dictionary.entries)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"key": key, "codes": self.g2p.codes, "phones": self.entry_phones}))
        self.word_phones: Dict[str, str] = {}

    def _phones_of(self, words: Sequence[str]) -> None:
        new = sorted(set(words) - set(self.word_phones))
        for w, p in zip(new, self.g2p.encode(new)):
            self.word_phones[w] = p

    def candidates(self, rows: Sequence[dict], flagged: Dict[str, List[int]]) -> Dict[str, List[str]]:
        """rows: scored utterances ({"id", "words": [{"w", ...}]}); flagged: id -> flagged word indices.
        Returns id -> candidate entries (empty list if nothing qualifies)."""
        from rapidfuzz import fuzz
        from rapidfuzz.process import cdist

        self._phones_of([w["w"] for r in rows for w in r["words"]])
        out = {}
        for r in rows:
            words = [w["w"] for w in r["words"]]
            per_flag = [windows_around(words, i) for i in flagged.get(r["id"], [])]
            wins = list(dict.fromkeys(x for ws in per_flag for x in ws))
            if not wins:
                out[r["id"]] = []
                continue
            col = {x: j for j, x in enumerate(wins)}
            P = cdist(self.entry_phones, ["".join(self.word_phones[t] for t in x.split()) for x in wins],
                      scorer=fuzz.ratio, score_cutoff=self.phone_threshold, workers=-1)
            G = cdist(self.dic.entries, wins, scorer=fuzz.ratio, score_cutoff=self.spell_threshold, workers=-1)
            S = np.minimum(P, G)
            S[(P < self.phone_threshold) | (G < self.spell_threshold)] = 0
            for x, j in col.items():
                if x in self.dic.index:
                    S[self.dic.index[x], j] = 0
            cands = []
            for ws in per_flag:
                best = S[:, [col[x] for x in ws]].max(axis=1)
                cands += [self.dic.entries[k] for k in np.argsort(-best)[:self.per_word] if best[k] > 0]
            out[r["id"]] = list(dict.fromkeys(cands))[:self.per_utterance]
        return out
