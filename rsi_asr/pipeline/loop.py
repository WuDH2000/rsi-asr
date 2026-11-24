"""The recursive loop with the label-free stopping rule.

Round t (t = 1, 2, ...):
  1. sample S_t from the unlabelled pool (``random.Random(seed + t)``, independently in every round);
  2. Listen + Look Up with the current model theta_{t-1};
  3. rho_t = fraction of S_t with at least one accepted correction; if rho_t < 2%, stop and keep theta_{t-1};
  4. Learn: fine-tune theta_{t-1} on the pseudo-labels -> theta_t.
The loop also stops after ``max_rounds`` rounds. Every step writes its output to ``output_dir``; running the
same command again resumes where it stopped.

Layout of ``output_dir``:
  config.yaml, state.json
  dictionary_phonemes.json      eSpeak phone strings of the dictionary entries (cache)
  rounds/round_XX/              sample.jsonl, listen/, redecode/, train.jsonl, stats.json
  models/round_XX/final         fine-tuned model theta_t
  eval/round_XX/                test predictions (only with data.test)
  summary.json                  original and final model, without and with the dictionary (Table 1 of the paper)
Only the latest round is kept on disk: once round t is recorded in state.json, the files of earlier rounds (their
data, models and test predictions) are deleted, so disk usage does not grow with the number of rounds. state.json
keeps the statistics and test scores of every round. The test predictions of the original model (eval/round_00)
are kept for the final comparison.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Optional

from ..config import Config
from ..dictionary import Dictionary, Retriever
from ..metrics import DomainWords, corpus_rates, paired_bootstrap
from ..training import train_round
from ..utils.io import log, read_json, read_jsonl, write_json, write_jsonl
from . import evaluate
from .learn import pseudo_label
from .round import listen_and_look_up
from .scorer import Scorer


class RSILoop:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.state = read_json(self.state_path) if self.state_path.is_file() else {
            "model": cfg.model.path, "model_round": 0, "rounds": [], "final_round": None, "stop_reason": None}
        self.dictionary = Dictionary.load(cfg.data.dictionary)
        self.scorer = Scorer(cfg)
        self._retriever: Optional[Retriever] = None
        self._pool = None
        self.test = read_jsonl(cfg.data.test) if cfg.data.test else None
        self.domain = DomainWords(self.dictionary) if self.test else None

    # -------------------------------------------------------------------------------------------------- helpers
    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            lk = self.cfg.lookup
            self._retriever = Retriever(self.dictionary, self.out / "dictionary_phonemes.json", lk.phone_threshold,
                                        lk.spell_threshold, lk.per_word, lk.per_utterance)
        return self._retriever

    def save(self) -> None:
        write_json(self.state_path, self.state)

    def prune(self, keep: int) -> None:
        """Delete the data, models and test predictions of rounds before ``keep``. Called only after
        ``state.json`` records round ``keep``, so an interrupted run always finds what it needs; files of a later
        round (written before an interruption) are kept and reused."""
        for sub in ("rounds", "models", "eval"):
            for d in sorted((self.out / sub).glob("round_*")):
                t = int(d.name.split("_")[1])
                if t < keep and not (sub == "eval" and t == 0):
                    shutil.rmtree(d)

    def sample(self, t: int, path: Path) -> list:
        if not path.is_file():
            if self._pool is None:
                self._pool = read_jsonl(self.cfg.data.pool)
            n = min(self.cfg.loop.sample_size, len(self._pool))
            rows = random.Random(self.cfg.loop.seed + t).sample(self._pool, n)
            write_jsonl(path, [{"id": r["id"], "audio": r["audio"]} for r in rows])
        return read_jsonl(path)

    def evaluate(self, t: int, model: str) -> dict:
        preds = evaluate.transcribe(self.cfg, self.scorer, model, self.test, self.out / "eval" / f"round_{t:02d}")
        return evaluate.score(preds, self.test, self.cfg.data.normalizer, self.domain)

    # ----------------------------------------------------------------------------------------------- one round
    def make_labels(self, t: int, model: str) -> dict:
        """Listen + Look Up on S_t with ``model``; writes train.jsonl and returns the round statistics."""
        rd = self.out / "rounds" / f"round_{t:02d}"
        stats_p = rd / "stats.json"
        if stats_p.is_file():
            return read_json(stats_p)
        rows = self.sample(t, rd / "sample.jsonl")
        initial, flagged, corrected, stats = listen_and_look_up(self.cfg, self.scorer, self.retriever,
                                                                self.dictionary, model, rows, rd)
        train, n_changed, n_mask_failed = [], 0, 0
        for r in rows:
            lab = pseudo_label(initial[r["id"]], corrected[r["id"]], flagged[r["id"]])
            if lab is None:
                continue
            n_changed += lab["changed"]
            n_mask_failed += lab["mask_failed"]
            train.append({"id": r["id"], "audio": r["audio"], "text": lab["text"], "mask_spans": lab["mask_spans"]})
        write_jsonl(rd / "train.jsonl", train)
        stats.update(train_rows=len(train), corrected_utterances=n_changed, mask_map_failed=n_mask_failed,
                     rho=n_changed / max(1, len(train)))
        write_json(stats_p, stats)
        return stats

    # ---------------------------------------------------------------------------------------------------- loop
    def run(self) -> str:
        c, st = self.cfg, self.state
        if self.test and c.loop.eval_each_round and "test_round0" not in st:
            st["test_round0"] = self.evaluate(0, st["model"])
            self.save()
            log(f"round 0 test {st['test_round0']}")
        self.prune(st["model_round"])
        while st["final_round"] is None:
            t = len(st["rounds"]) + 1
            if t > c.loop.max_rounds:
                st["final_round"], st["stop_reason"] = t - 1, f"max_rounds={c.loop.max_rounds}"
                break
            prev = st["model"]
            stats = self.make_labels(t, prev)
            log(f"round {t}: rho = {stats['rho']:.4f} ({stats})")
            if stats["rho"] < c.loop.stop_rho:
                st["rounds"].append({"round": t, "stats": stats, "trained": False})
                st["final_round"], st["stop_reason"] = t - 1, f"rho_{t}={stats['rho']:.4f} < {c.loop.stop_rho}"
                self.save()
                self.prune(t - 1)
                break
            model = train_round(c.model.backend, prev, self.out / "rounds" / f"round_{t:02d}" / "train.jsonl",
                                self.out / "models" / f"round_{t:02d}", c.learn, c.num_gpus, c.model.language)
            rec = {"round": t, "stats": stats, "trained": True}
            if self.test and c.loop.eval_each_round:
                rec["test"] = self.evaluate(t, model)
                log(f"round {t} test {rec['test']}")
            st["rounds"].append(rec)
            st["model"], st["model_round"] = model, t
            self.save()
            self.prune(t)
        self.save()
        final = st["model"]
        log(f"stopped ({st['stop_reason']}); final model = round {st['final_round']}: {final}")
        if self.test and c.loop.eval_with_dictionary and "test_final_with_dictionary" not in st:
            wd = self.out / "eval" / f"round_{st['final_round']:02d}_with_dictionary"
            preds = evaluate.transcribe_with_dictionary(c, self.scorer, self.retriever, self.dictionary, final,
                                                        self.test, wd)
            st["test_final_with_dictionary"] = evaluate.score(preds, self.test, c.data.normalizer, self.domain)
            self.save()
            log(f"final model + dictionary: {st['test_final_with_dictionary']}")
        if self.test and c.loop.eval_with_dictionary:
            self.summarize()
        return final

    def summarize(self) -> dict:
        """Original and final model, each without and with the dictionary, and the paired bootstrap of the final
        model against the original model + dictionary (one row of Table 1 of the paper). Writes summary.json."""
        c, st, ev = self.cfg, self.state, self.out / "eval"
        f = st["final_round"]
        preds = {
            "original": evaluate.transcribe(c, self.scorer, c.model.path, self.test, ev / "round_00"),
            "original + dictionary": evaluate.transcribe_with_dictionary(
                c, self.scorer, self.retriever, self.dictionary, c.model.path, self.test,
                ev / "original_with_dictionary"),
            "RSI-ASR": evaluate.transcribe(c, self.scorer, st["model"], self.test, ev / f"round_{f:02d}"),
            "RSI-ASR + dictionary": evaluate.transcribe_with_dictionary(
                c, self.scorer, self.retriever, self.dictionary, st["model"], self.test,
                ev / f"round_{f:02d}_with_dictionary"),
        }
        utt = {k: evaluate.utterance_level(p, self.test, c.data.normalizer, self.domain) for k, p in preds.items()}
        out = {"final_round": f, "stop_reason": st["stop_reason"]}
        out.update({k: corpus_rates(u) for k, u in utt.items()})
        base, new = utt["original + dictionary"], utt["RSI-ASR"]
        rel, lo, hi = paired_bootstrap([x.errors for x in base], [x.ref_words for x in base], [x.errors for x in new])
        out["RSI-ASR vs original + dictionary"] = {"wer_relative_change": rel, "ci95": [lo, hi]}
        write_json(self.out / "summary.json", out)
        log("summary: " + ", ".join(f"{k} WER {v['wer']:.4f}" for k, v in out.items() if isinstance(v, dict)
                                     and "wer" in v) + f"; RSI-ASR vs original + dictionary {rel:+.2%} "
            f"[{lo:+.2%}, {hi:+.2%}]")
        return out
