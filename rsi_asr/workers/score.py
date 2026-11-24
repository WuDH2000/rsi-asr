"""Single-GPU worker: decode a manifest and write one scored record per utterance (resumable).

    python -m rsi_asr.workers.score --backend qwen --model <path> --input in.jsonl --output out.jsonl \
        [--num_samples 4] [--use_context 1]

With --use_context 1 each input row's ``context`` list (dictionary candidates) is given to the model.
--num_samples 0 gives greedy decoding with confidences only (used for evaluation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..models import BACKENDS, load_backend
from ..utils.io import read_jsonl


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True, choices=BACKENDS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num_samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--use_context", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--language", default="en", help="forced language (whisper)")
    ap.add_argument("--context_max_tokens", type=int, default=190, help="prompt budget (whisper)")
    a = ap.parse_args(argv)

    rows = read_jsonl(a.input)
    out = Path(a.output)
    done = {json.loads(l)["id"] for l in open(out) if l.strip()} if out.is_file() else set()
    todo = [r for r in rows if r["id"] not in done]
    if not todo:
        return
    model = load_backend(a.backend, a.model, batch_size=a.batch_size, max_new_tokens=a.max_new_tokens,
                         language=a.language, context_max_tokens=a.context_max_tokens)
    bs = model.context_batch_size() if a.use_context else model.batch_size
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), bs):
            for rec in model.score_batch(todo[b:b + bs], a.num_samples, a.temperature, a.top_p, bool(a.use_context)):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(b + bs, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
