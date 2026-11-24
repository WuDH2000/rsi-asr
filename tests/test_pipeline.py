from rsi_asr.config import ListenConfig
from rsi_asr.dictionary import Dictionary
from rsi_asr.pipeline.learn import pseudo_label
from rsi_asr.pipeline.listen import flag, uncertainty
from rsi_asr.pipeline.lookup import plausible, verify

CFG = ListenConfig()


def rec(words, confs=None, dis=None, raw=None):
    confs = confs or [0.99] * len(words)
    dis = dis or [0.0] * len(words)
    return {"id": "u", "prediction": " ".join(words), "raw": raw if raw is not None else " ".join(words),
            "words": [{"w": w, "conf": c, "disagreement": d} for w, c, d in zip(words, confs, dis)]}


def test_uncertainty_and_flag():
    assert uncertainty({"conf": 0.5, "disagreement": 0.0}, CFG) == 1.0
    assert uncertainty({"conf": 0.9, "disagreement": 0.25}, CFG) < 1
    assert uncertainty({"conf": 0.9, "disagreement": 0.5}, CFG) >= 1
    d = Dictionary(["temasek point"])
    r = rec(["meet", "at", "masik", "point", "zxqvy"], confs=[0.99, 0.99, 0.3, 0.99, 0.99])
    # "masik": low confidence; "zxqvy": rare in general English and absent from the dictionary
    assert flag([r], d, CFG)["u"] == [2, 4]


def test_plausible():
    assert plausible("a b c".split(), "a b d".split())
    assert not plausible("a b c".split(), "x x x x".split())
    assert not plausible("a b c d e f".split(), "a b".split())


def test_verify_accepts_confident_local_correction():
    p1 = rec(["meet", "at", "masik", "point"], confs=[0.99, 0.99, 0.3, 0.99])
    p2 = rec(["meet", "at", "temasek", "point"])
    assert verify(p1, p2, [2], CFG) == ["meet", "at", "temasek", "point"]


def test_verify_rejects_uncertain_or_non_local_corrections():
    p1 = rec(["meet", "at", "masik", "point"], confs=[0.99, 0.99, 0.3, 0.99])
    # the new word is itself uncertain
    p2 = rec(["meet", "at", "temasek", "point"], confs=[0.99, 0.99, 0.4, 0.99])
    assert verify(p1, p2, [2], CFG) is None
    # an edit at an unflagged position rejects the whole re-decode
    p2 = rec(["greet", "at", "temasek", "point"])
    assert verify(p1, p2, [2], CFG) is None
    # pure deletions are not accepted
    p2 = rec(["meet", "at", "point"])
    assert verify(p1, p2, [2], CFG) is None


def test_pseudo_label_applies_correction_and_masks_uncorrected_flags():
    raw = "language English<asr_text>Abby, meet at Masik Point."
    p1 = rec(["abby", "meet", "at", "masik", "point"], confs=[0.4, 0.99, 0.99, 0.3, 0.99], raw=raw)
    lab = pseudo_label(p1, ["abby", "meet", "at", "temasek", "point"], [0, 3])
    assert lab["text"] == "language English<asr_text>Abby, meet at Temasek Point."
    assert lab["changed"]
    (s, e), = lab["mask_spans"]
    assert lab["text"][s:e] == "Abby,"          # flagged but uncorrected word: no loss
    lab = pseudo_label(p1, None, [0, 3])
    assert lab["text"] == raw and not lab["changed"] and len(lab["mask_spans"]) == 2
