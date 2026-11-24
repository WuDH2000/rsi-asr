"""Domain dictionary: a plain list of entries (words or short phrases), normalised with ``basic_norm``."""
from __future__ import annotations

import collections
import json
from functools import cached_property
from pathlib import Path
from typing import Iterable, List

from ..text.normalize import basic_norm

# function words are not allowed at the edges of an n-gram entry
STOPWORDS = set("""a an the and or but of at in on to for from by with as is are was were be been
am i you he she it we they me him her us them my your his its our their this that these those there here
what which who whom whose when where why how do does did have has had not no yes so if then than too very
can could will would shall should may might must about into over under up down out off again further once
first last near behind beside between next also just only all any some such own same other more most
s m re ve ll d t""".split())


class Dictionary:
    def __init__(self, entries: Iterable[str]):
        seen = dict.fromkeys(e for e in (basic_norm(x) for x in entries) if e)
        self.entries: List[str] = list(seen)
        self.index = {e: i for i, e in enumerate(self.entries)}

    @classmethod
    def load(cls, path) -> "Dictionary":
        """Read a dictionary: ``.txt`` (one entry per line) or ``.json`` (a list, or {"entries": [...]})."""
        path = Path(path)
        if path.suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            entries = obj if isinstance(obj, list) else obj.get("entries", obj.get("dic"))
        else:
            entries = path.read_text(encoding="utf-8").splitlines()
        return cls(entries)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(self.entries) + "\n", encoding="utf-8")

    @cached_property
    def unigrams(self) -> set:
        """Every word that occurs in some entry."""
        return {w for e in self.entries for w in e.split()}

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, entry: str) -> bool:
        return entry in self.index


def build_ngram_dictionary(texts: Iterable[str], max_n: int = 3, min_count: int = 3,
                           min_letters: int = 4) -> Dictionary:
    """Dictionary from in-domain text that is not paired with the pool audio: all 1..``max_n``-word n-grams
    occurring at least ``min_count`` times, without a function word at either edge and with at least
    ``min_letters`` letters."""
    cnt = collections.Counter()
    for text in texts:
        t = basic_norm(text).split()
        for n in range(1, max_n + 1):
            for i in range(len(t) - n + 1):
                g = t[i:i + n]
                if g[0] in STOPWORDS or g[-1] in STOPWORDS:
                    continue
                cnt[" ".join(g)] += 1
    return Dictionary(e for e, c in cnt.items() if c >= min_count and len(e.replace(" ", "")) >= min_letters)
