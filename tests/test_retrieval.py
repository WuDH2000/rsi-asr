import pytest

pytest.importorskip("espeakng_loader")
pytest.importorskip("phonemizer")

from rsi_asr.dictionary import Dictionary, Retriever  # noqa: E402
from rsi_asr.dictionary.retrieval import windows_around  # noqa: E402


def test_windows_around():
    w = ["a", "b", "c", "d"]
    assert windows_around(w, 1) == ["b", "a b", "b c", "a b c", "b c d"]
    assert windows_around(w, 0) == ["a", "a b", "a b c"]


def test_retrieval_by_sound_and_spelling(tmp_path):
    d = Dictionary(["temasek", "karlsruhe", "tampines", "bedok"])
    retr = Retriever(d, tmp_path / "ph.json")
    rows = [{"id": "u", "words": [{"w": w} for w in "meet at masik point".split()]},
            {"id": "v", "words": [{"w": w} for w in "fly to cars rule".split()]},
            {"id": "x", "words": [{"w": w} for w in "nothing flagged".split()]}]
    c = retr.candidates(rows, {"u": [2], "v": [2, 3], "x": []})
    assert "temasek" in c["u"] and "bedok" not in c["u"]
    assert "karlsruhe" in c["v"]
    assert c["x"] == []
    # the phone cache is reused and gives the same result
    assert Retriever(d, tmp_path / "ph.json").candidates(rows, {"u": [2], "v": [2, 3], "x": []}) == c
