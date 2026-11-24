#!/usr/bin/env python3
"""Prepare the Singapore English (NSC Part 2) data used in the paper.

Source: the ASR-PART2-Train and ASR-PART2-Test splits of MERaLiON/Multitask-National-Speech-Corpus-v1 on the
Hugging Face Hub (access must be requested; the corpus is licensed by IMDA Singapore). Utterance ids follow
"part002_<split>_<parquet file index>_<row index>" over the sorted parquet files of a split.

Outputs (in --out):
  pool.jsonl             unlabelled speech: {"id", "audio"}; ids and order from ids/pool.txt.gz
                         (2,319,322 utterances; the order fixes the per-round samples)
  dictionary_text.jsonl  in-domain text for the dictionary, not paired with the pool audio (150,000 transcripts)
  dictionary.txt         the n-gram dictionary built from it (51,262 entries)
  test.jsonl             1,000 test utterances with references {"id", "audio", "text", "raw_transcription"}
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rsi_asr.dictionary import build_ngram_dictionary  # noqa: E402
from rsi_asr.text.normalize import basic_norm  # noqa: E402

IDS = Path(__file__).resolve().parent / "ids"
SPEAKER_TAG = re.compile(r"<\s*Speaker\s*\d+\s*>\s*:?", re.IGNORECASE)


def read_ids(name):
    p = IDS / name
    with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as f:
        return [x.strip() for x in f if x.strip()]


def iterate(source: Path, split: str):
    """(id, audio bytes, raw transcription) over the split, in id order."""
    files = sorted((source / f"ASR-PART2-{split.capitalize()}").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {source}/ASR-PART2-{split.capitalize()}")
    for fi, f in enumerate(files):
        row = 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=512, columns=["context", "answer"]):
            for r in batch.to_pylist():
                yield f"part002_{split}_{fi:05d}_{row:06d}", (r.get("context") or {}).get("bytes"), \
                    (r.get("answer") or "").strip()
                row += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="local snapshot of MERaLiON/Multitask-National-Speech-Corpus-v1")
    ap.add_argument("--out", default="data/nsc")
    a = ap.parse_args()
    out = Path(a.out)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    test_ids = read_ids("test.txt")
    want_test = set(test_ids)
    test = {}
    for uid, audio, raw in iterate(Path(a.source), "test"):
        if uid in want_test and audio:
            path = audio_dir / f"{uid}.wav"
            if not path.exists():
                path.write_bytes(audio)
            test[uid] = {"id": uid, "audio": str(path.resolve()),
                         "text": basic_norm(SPEAKER_TAG.sub(" ", raw)), "raw_transcription": raw}
    if len(test) != len(test_ids):
        raise RuntimeError(f"{len(test_ids) - len(test)} test ids not found in the source; check the dataset snapshot")
    with open(out / "test.jsonl", "w") as f:
        for uid in test_ids:
            f.write(json.dumps(test[uid], ensure_ascii=False) + "\n")

    pool_ids, dict_order = read_ids("pool.txt.gz"), read_ids("dictionary_text.txt.gz")
    want_pool, dict_ids = set(pool_ids), set(dict_order)
    pool, dict_by_id = {}, {}
    for uid, audio, raw in iterate(Path(a.source), "train"):
        if uid in dict_ids:
            dict_by_id[uid] = basic_norm(SPEAKER_TAG.sub(" ", raw))
        elif uid in want_pool and audio:
            path = audio_dir / f"{uid}.wav"
            if not path.exists():
                path.write_bytes(audio)
            pool[uid] = str(path.resolve())
    missing = [u for u in pool_ids if u not in pool]
    if missing or len(dict_by_id) != len(dict_ids):
        raise RuntimeError(f"{len(missing)} pool ids and {len(dict_ids) - len(dict_by_id)} dictionary-text ids "
                           "not found in the source; check the dataset snapshot")
    with open(out / "pool.jsonl", "w") as f:
        for uid in pool_ids:
            f.write(json.dumps({"id": uid, "audio": pool[uid]}) + "\n")
    # the listed order is kept: it fixes the order of the dictionary entries
    dict_text = [{"id": uid, "text": dict_by_id[uid]} for uid in dict_order]
    with open(out / "dictionary_text.jsonl", "w") as f:
        for r in dict_text:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    d = build_ngram_dictionary(r["text"] for r in dict_text)
    d.save(out / "dictionary.txt")
    print(f"test {len(test)}, pool {len(pool)}, dictionary text {len(dict_text)}, dictionary {len(d)} entries")


if __name__ == "__main__":
    main()
