"""Run the scoring workers (:mod:`rsi_asr.workers.score`) on all GPUs."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

from ..config import Config
from ..utils.parallel import run_sharded


class Scorer:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def __call__(self, model: str, rows: List[dict], work_dir: Path, num_samples: int,
                 use_context: bool = False) -> Dict[str, dict]:
        """Scored record per utterance id (``rows`` need "id", "audio" and, with context, "context")."""
        c = self.cfg

        def cmd(inp: Path, out: Path) -> List[str]:
            return [sys.executable, "-m", "rsi_asr.workers.score", "--backend", c.model.backend, "--model", model,
                    "--input", str(inp), "--output", str(out), "--num_samples", str(num_samples),
                    "--temperature", str(c.listen.temperature), "--top_p", str(c.listen.top_p),
                    "--use_context", str(int(use_context)), "--batch_size", str(c.listen.batch_size),
                    "--max_new_tokens", str(c.listen.max_new_tokens), "--language", c.model.language,
                    "--context_max_tokens", str(c.lookup.context_max_tokens)]

        return run_sharded(cmd, rows, work_dir, c.num_gpus)
