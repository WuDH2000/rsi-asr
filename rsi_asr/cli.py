"""Command-line interface.

  rsi-asr run              run the recursive loop from a YAML config
  rsi-asr transcribe       decode a test set with a model, with or without the dictionary
  rsi-asr score            WER / domain-word error of predictions, optionally against a baseline (paired bootstrap)
  rsi-asr build-dictionary build an n-gram dictionary from in-domain text
  rsi-asr interpolate      weight interpolation with the original model (WiSE-FT)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _run(a):
    import yaml

    from .config import Config
    from .pipeline.loop import RSILoop

    cfg = Config.load(a.config, a.override)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.output_dir) / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    print(RSILoop(cfg).run())


def _transcribe(a):
    from .config import Config
    from .dictionary import Dictionary, Retriever
    from .pipeline import evaluate
    from .pipeline.scorer import Scorer
    from .utils.io import read_jsonl

    cfg = Config.load(a.config, a.override)
    rows = read_jsonl(a.input)
    scorer = Scorer(cfg)
    if a.with_dictionary:
        dic = Dictionary.load(cfg.data.dictionary)
        lk = cfg.lookup
        retr = Retriever(dic, Path(cfg.output_dir) / "dictionary_phonemes.json", lk.phone_threshold,
                         lk.spell_threshold, lk.per_word, lk.per_utterance)
        evaluate.transcribe_with_dictionary(cfg, scorer, retr, dic, a.model, rows, Path(a.out_dir))
    else:
        evaluate.transcribe(cfg, scorer, a.model, rows, Path(a.out_dir))
    print(Path(a.out_dir) / "predictions.jsonl")


def _score(a):
    from .dictionary import Dictionary
    from .metrics import DomainWords, corpus_rates, paired_bootstrap, utterance_errors
    from .text.normalize import NORMALIZERS
    from .utils.io import read_jsonl

    norm = NORMALIZERS[a.normalizer]
    test = read_jsonl(a.test)
    domain = DomainWords(Dictionary.load(a.dictionary), a.domain_zipf) if a.dictionary else None

    def errs(path):
        by = {p["id"]: p["text"] for p in read_jsonl(path)}
        return [utterance_errors(norm(r["text"]), norm(by.get(r["id"], "")), domain) for r in test]

    new = errs(a.pred)
    out = {"pred": corpus_rates(new)}
    if a.baseline:
        base = errs(a.baseline)
        out["baseline"] = corpus_rates(base)
        rel, lo, hi = paired_bootstrap([x.errors for x in base], [x.ref_words for x in base], [x.errors for x in new],
                                       resamples=a.resamples)
        out["wer_relative_change"] = {"estimate": rel, "ci95": [lo, hi]}
        if domain:
            rel, lo, hi = paired_bootstrap([x.domain_errors for x in base], [x.domain_words for x in base],
                                           [x.domain_errors for x in new], resamples=a.resamples)
            out["domain_word_error_relative_change"] = {"estimate": rel, "ci95": [lo, hi]}
    print(json.dumps(out, indent=1))


def _build_dictionary(a):
    from .dictionary import build_ngram_dictionary
    from .utils.io import read_jsonl

    texts = [r[a.field] for r in read_jsonl(a.text)]
    d = build_ngram_dictionary(texts, a.max_n, a.min_count, a.min_letters)
    d.save(a.out)
    print(f"{len(d)} entries -> {a.out}")


def _interpolate(a):
    from .tools.interpolate import interpolate

    interpolate(a.adapted, a.original, a.lam, a.out)
    print(a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rsi-asr", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the recursive loop")
    p.add_argument("--config", required=True)
    p.add_argument("-o", "--override", action="append", default=[], help="section.key=value")
    p.set_defaults(fn=_run)

    p = sub.add_parser("transcribe", help="decode a manifest")
    p.add_argument("--config", required=True, help="supplies the backend, dictionary and decoding settings")
    p.add_argument("-o", "--override", action="append", default=[])
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--with_dictionary", action="store_true")
    p.set_defaults(fn=_transcribe)

    p = sub.add_parser("score", help="score predictions")
    p.add_argument("--test", required=True, help="JSONL with id and reference text")
    p.add_argument("--pred", required=True, help="JSONL with id and text")
    p.add_argument("--baseline", default="", help="predictions of a baseline system (paired bootstrap)")
    p.add_argument("--normalizer", default="basic", choices=["basic", "number", "atc"])
    p.add_argument("--dictionary", default="", help="dictionary for the domain-word error rate")
    p.add_argument("--domain_zipf", type=float, default=3.5)
    p.add_argument("--resamples", type=int, default=2000)
    p.set_defaults(fn=_score)

    p = sub.add_parser("build-dictionary", help="n-gram dictionary from in-domain text")
    p.add_argument("--text", required=True, help="JSONL with a text field")
    p.add_argument("--field", default="text")
    p.add_argument("--out", required=True)
    p.add_argument("--max_n", type=int, default=3)
    p.add_argument("--min_count", type=int, default=3)
    p.add_argument("--min_letters", type=int, default=4)
    p.set_defaults(fn=_build_dictionary)

    p = sub.add_parser("interpolate", help="weight interpolation with the original model")
    p.add_argument("--adapted", required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--lam", type=float, default=0.5, help="weight of the adapted model")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=_interpolate)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
