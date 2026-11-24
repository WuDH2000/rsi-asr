"""One pass of Listen and Look Up over a set of utterances: flag, retrieve, re-decode, verify.

Used both to build the pseudo-labels of a round and to apply the dictionary at test time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ..config import Config
from ..dictionary import Dictionary, Retriever
from . import listen, lookup
from .scorer import Scorer


def listen_and_look_up(cfg: Config, scorer: Scorer, retriever: Retriever, dictionary: Dictionary, model: str,
                       rows: List[dict], work_dir: Path):
    """Returns (initial, flagged, corrected, stats):

    initial   id -> scored record of the initial hypothesis;
    flagged   id -> flagged word indices;
    corrected id -> self-verified corrected words, or None;
    stats     counts for logging.
    """
    work_dir = Path(work_dir)
    initial = scorer(model, rows, work_dir / "listen", cfg.listen.num_samples)
    scored = [initial[r["id"]] for r in rows]
    flagged = listen.flag(scored, dictionary, cfg.listen)
    cands = retriever.candidates(scored, flagged)
    with_ctx = [dict(r, context=cands[r["id"]]) for r in rows if cands[r["id"]]]
    redecoded = scorer(model, with_ctx, work_dir / "redecode", cfg.listen.num_samples, use_context=True)
    corrected: Dict[str, Optional[List[str]]] = {
        r["id"]: lookup.verify(initial[r["id"]], redecoded.get(r["id"]), flagged[r["id"]], cfg.listen) for r in rows}
    stats = {"utterances": len(rows), "words": sum(len(x["words"]) for x in scored),
             "flagged_words": sum(len(v) for v in flagged.values()), "with_candidates": len(with_ctx),
             "verified": sum(v is not None for v in corrected.values())}
    return initial, flagged, corrected, stats
