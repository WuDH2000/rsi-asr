import pytest

from rsi_asr.config import Config
from rsi_asr.dictionary import Dictionary, build_ngram_dictionary
from rsi_asr.metrics import DomainWords, corpus_rates, paired_bootstrap, utterance_errors


def test_wer_and_domain_word_error():
    dw = DomainWords(Dictionary(["tampines", "pasir ris"]))
    assert dw.words == {"tampines", "pasir", "ris"}
    e = utterance_errors("go to tampines now", "go to tam pines now", dw)
    assert (e.errors, e.ref_words) == (2, 4)
    assert (e.domain_errors, e.domain_words) == (1, 1)
    # an inserted domain word of the utterance counts as a domain-word error
    e = utterance_errors("tampines", "tampines tampines", dw)
    assert (e.domain_errors, e.domain_words) == (1, 1)
    r = corpus_rates([utterance_errors("a b", "a c"), utterance_errors("c d", "c d")])
    assert r["wer"] == 0.25


def test_paired_bootstrap():
    est, lo, hi = paired_bootstrap([2, 2, 2, 2], [10] * 4, [1, 1, 1, 1], resamples=200)
    assert est == pytest.approx(-0.5) and lo == pytest.approx(-0.5) and hi == pytest.approx(-0.5)


def test_ngram_dictionary():
    d = build_ngram_dictionary(["go to tampines mall"] * 3 + ["the mall"], min_count=3)
    assert "tampines mall" in d and "tampines" in d and "go" not in d and "to tampines" not in d


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  backend: whisper\nloop:\n  sample_size: 7000\n")
    c = Config.load(p, ["loop.max_rounds=3", "learn.learning_rate=1e-5"])
    assert (c.model.backend, c.loop.sample_size, c.loop.max_rounds) == ("whisper", 7000, 3)
    assert c.learn.learning_rate == 1e-5 and c.listen.num_samples == 4
    p.write_text("loop:\n  bogus: 1\n")
    with pytest.raises(ValueError):
        Config.load(p)
