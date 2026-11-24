"""Text normalisers.

``basic_norm`` is used everywhere inside the pipeline (word alignment, dictionary lookup). ``number_norm`` and
``atc_norm`` are scoring normalisers: they are applied identically to references and hypotheses so that only
the value of a number is scored, not the way it is written.
"""
from __future__ import annotations

import re
import unicodedata


def basic_norm(text: str) -> str:
    """NFKC, lower case, every character that is not a letter, mark or digit becomes a space."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(ch if unicodedata.category(ch)[0] in "LMN" or ch == " " else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------------------------------------
# number_norm: spelled-out and written numbers map to one canonical form, one digit per token
#   "nineteen fifty four" = "1954" = "1 9 5 4";  "two hundred and five" = "2 0 5";  "eight three o" = "8 3 0";
#   ordinals: "second" = "2nd" = "2 th";  "4.5" = "four point five" = "4 p 5";  "s1043825q" = "s 1 0 4 ... q".
# ----------------------------------------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                      "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
        "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
        "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
        "hundredth": 100, "thousandth": 1000}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 1000000}
_DIGIT_ORD = re.compile(r"^(\d+)(st|nd|rd|th)$")


def _kind(tok, in_run):
    if tok.isdigit():
        return "digit"
    if _DIGIT_ORD.match(tok) or tok in _ORD:
        return "ord"
    if tok in _UNITS or tok in _TENS or tok in _SCALE:
        return "word"
    if tok in ("o", "oh") and in_run:
        return "word"
    return None


def _run_to_digits(run):
    out, cur, total, last = [], None, 0, None

    def close():
        nonlocal cur, total, last
        if cur is not None or total:
            out.append(str(total + (cur or 0)))
        cur, total, last = None, 0, None

    for t in run:
        if t == "and":
            continue
        if t == "point":
            close()
            out.append("p")
            continue
        if t.isdigit():
            close()
            out.append(t)
            continue
        v = 0 if t in ("o", "oh") else _UNITS.get(t, _TENS.get(t))
        if t in _SCALE:
            if _SCALE[t] == 100:
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * _SCALE[t]
                cur = None
            last = "scale"
            continue
        if t in _TENS:
            if last not in (None, "scale"):
                close()
            cur = (cur or 0) + v
            last = "tens"
            continue
        if v >= 10:
            if last not in (None, "scale"):
                close()
            cur = (cur or 0) + v
            last = "teen"
            continue
        if last in ("tens", "scale"):
            cur = (cur or 0) + v
            last = "unit"
            continue
        close()
        cur, last = v, "unit"
    close()
    return "".join(out)


def _canon_numbers(text):
    toks, out, i = text.split(), [], 0
    while i < len(toks):
        if _kind(toks[i], False) is None:
            out.append(toks[i])
            i += 1
            continue
        run, ordinal = [], False
        while i < len(toks):
            t = toks[i]
            k = _kind(t, bool(run))
            if k is None and run and t in ("and", "point") and i + 1 < len(toks) and _kind(toks[i + 1], True):
                run.append(t)
                i += 1
                continue
            if k is None:
                break
            if k == "ord":
                m = _DIGIT_ORD.match(t)
                run.append(m.group(1) if m else _ORD[t])
                ordinal = True
                i += 1
                break
            run.append(t)
            i += 1
        if ordinal and isinstance(run[-1], int):
            v = run.pop()
            if run and run[-1] in _TENS and v < 10:
                v += _TENS[run.pop()]
            s = _run_to_digits(run) + str(v) if run else str(v)
        else:
            s = _run_to_digits([str(x) for x in run])
        out.append(" ".join(s) + (" th" if ordinal else ""))
    return " ".join(out)


def _pre_numbers(text):
    text = re.sub(r"(?<=\d)\.(?=\d)", " point ", text or "")
    text = re.sub(r"\$\s?(\d+)", r"\1 dollars", text)
    text = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])(?!(?:st|nd|rd|th)\b)", " ", text)
    return text.replace("%", " percent ")


def number_norm(text: str) -> str:
    """Scoring normaliser for general speech (used for NSC): numbers are scored by value, one digit per token."""
    return _canon_numbers(basic_norm(_pre_numbers(text)))


# ----------------------------------------------------------------------------------------------------------
# atc_norm: ATC references spell every digit ("one three four decimal five"); digits in the output are spelled
# the same way.
# ----------------------------------------------------------------------------------------------------------
_DIGIT_WORDS = "zero one two three four five six seven eight nine".split()


def atc_norm(text: str) -> str:
    """Scoring normaliser for air-traffic-control speech (used for ATCOSIM)."""
    text = re.sub(r"(?<=\d)[.,](?=\d)", " decimal ", text or "")
    text = re.sub(r"\d", lambda m: f" {_DIGIT_WORDS[int(m.group())]} ", text)
    return basic_norm(text)


NORMALIZERS = {"basic": basic_norm, "number": number_norm, "atc": atc_norm}
