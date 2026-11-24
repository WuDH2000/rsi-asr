"""Test-set decoding (with or without the dictionary) and scoring. Reference transcripts are used only here."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ..config import Config
from ..dictionary import Dictionary, Retriever
from ..metrics import DomainWords, UtteranceErrors, corpus_rates, utterance_errors
from ..text.normalize import NORMALIZERS
from ..text.words import split_prefix
from ..utils.io import read_jsonl, write_jsonl
from .learn import apply_correction
from .round import listen_and_look_up
from .scorer import Scorer


def transcribe(cfg: Config, scorer: Scorer, model: str, rows: List[dict], work_dir: Path) -> List[dict]:
    """Greedy decoding without the dictionary. Returns [{"id", "text"}] (transcript body, raw casing)."""
    out_p = Path(work_dir) / "predictions.jsonl"
    if out_p.is_file():
        return read_jsonl(out_p)
    rec = scorer(model, rows, Path(work_dir) / "decode", num_samples=0)
    preds = [{"id": r["id"], "text": split_prefix(rec[r["id"]]["raw"])[1]} for r in rows]
    write_jsonl(out_p, preds)
    return preds


def transcribe_with_dictionary(cfg: Config, scorer: Scorer, retriever: Retriever, dictionary: Dictionary,
                               model: str, rows: List[dict], work_dir: Path) -> List[dict]:
    """The model + dictionary at test time: the Listen and Look Up stages applied to each test utterance."""
    out_p = Path(work_dir) / "predictions.jsonl"
    if out_p.is_file():
        return read_jsonl(out_p)
    initial, flagged, corrected, _ = listen_and_look_up(cfg, scorer, retriever, dictionary, model, rows, work_dir)
    preds = []
    for r in rows:
        _, body, _, _ = apply_correction(initial[r["id"]], corrected[r["id"]], flagged[r["id"]])
        preds.append({"id": r["id"], "text": body})
    write_jsonl(out_p, preds)
    return preds


def utterance_level(preds: List[dict], test_rows: List[dict], normalizer: str = "basic",
                    domain: Optional[DomainWords] = None) -> List[UtteranceErrors]:
    norm = NORMALIZERS[normalizer]
    by_id = {p["id"]: p["text"] for p in preds}
    return [utterance_errors(norm(r["text"]), norm(by_id.get(r["id"], "")), domain) for r in test_rows]


def score(preds: List[dict], test_rows: List[dict], normalizer: str = "basic",
          domain: Optional[DomainWords] = None) -> Dict[str, float]:
    return corpus_rates(utterance_level(preds, test_rows, normalizer, domain))
