"""eSpeak grapheme-to-phoneme conversion (via phonemizer) with phones encoded as single characters, so that
pronunciation similarity can be computed as a normalised edit similarity over strings."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

_SUPRASEGMENTALS = str.maketrans("", "", "ˈˌ˥˦˧˨˩ꜛꜜ↑↓")


def _normalize_phone(phone: str) -> str:
    """Remove stress and tone marks, keep segmental information."""
    phone = phone.translate(_SUPRASEGMENTALS).strip()
    phone = re.sub(r"(?<=\D)[0-5]+$", "", phone)
    return phone.replace(".", "").strip()


_HAN = r"㐀-䶿一-鿿豈-﫿"
_TAMIL = r"஀-௿"
_SPANS = re.compile(rf"[{_HAN}]+|[{_TAMIL}]+|[^{_HAN}{_TAMIL}]+")


class Phonemizer:
    """Batched eSpeak G2P. ``encode`` returns one string per text with one character per phone.

    Han and Tamil spans of a text are read with the Mandarin and Tamil voices, everything else with ``voice``;
    a span without a Latin letter in the default voice is skipped (eSpeak would read digits or symbols aloud).
    """

    def __init__(self, voice: str = "en-us", codes: Dict[str, str] | None = None):
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.voice = voice
        self._backends = {}
        self.codes: Dict[str, str] = dict(codes or {})

    def _backend(self, voice: str):
        if voice not in self._backends:
            from phonemizer.backend import EspeakBackend
            self._backends[voice] = EspeakBackend(voice, preserve_punctuation=False, with_stress=True,
                                                  language_switch="remove-flags", words_mismatch="ignore")
        return self._backends[voice]

    def phones(self, texts: Sequence[str]) -> List[List[str]]:
        from phonemizer.separator import Separator

        jobs: Dict[str, list] = {}
        spans_of = []
        for ti, text in enumerate(texts):
            spans = []
            for span in _SPANS.findall(text):
                if re.search(f"[{_HAN}]", span):
                    v = "cmn"
                elif re.search(f"[{_TAMIL}]", span):
                    v = "ta"
                elif re.search(r"[A-Za-z]", span):
                    v = self.voice
                else:
                    continue
                jobs.setdefault(v, []).append((ti, len(spans), span))
                spans.append(v)
            spans_of.append(spans)
        done = {}
        for v, items in jobs.items():
            ipa = self._backend(v).phonemize([s for _, _, s in items], separator=Separator(phone=" ", word=" | "),
                                             strip=True)
            for (ti, si, _), value in zip(items, ipa):
                done[ti, si] = [p for p in (_normalize_phone(x) for x in re.split(r"\s+|\|", value.strip())) if p]
        return [[p for si in range(len(spans_of[ti])) for p in done[ti, si]] for ti in range(len(texts))]

    def encode(self, texts: Sequence[str], chunk: int = 5000) -> List[str]:
        out = []
        for i in range(0, len(texts), chunk):
            for ph in self.phones(list(texts[i:i + chunk])):
                out.append("".join(self.codes.setdefault(p, chr(0x4E00 + len(self.codes))) for p in ph))
        return out
