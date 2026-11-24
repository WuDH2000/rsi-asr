#!/usr/bin/env python3
"""Prepare the ATCOSIM data used in the paper (air-traffic-control speech, standard train/test split of the
Hugging Face dataset Jzuluaga/atcosim_corpus).

Outputs (in --out):
  pool.jsonl   unlabelled speech: the training audio without transcripts {"id", "audio"} (7,603 utterances)
  test.jsonl   test utterances with references {"id", "audio", "text"} (1,892 utterances)
Audio is converted to 16 kHz mono WAV; utterances shorter than 0.5 s or longer than 30 s are dropped.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rsi_asr.text.normalize import basic_norm  # noqa: E402


def to_wav(data: bytes, dst: Path) -> float:
    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    sf.write(dst, wav, 16000, subtype="PCM_16")
    return len(wav) / 16000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="", help="local snapshot of Jzuluaga/atcosim_corpus (downloaded if empty)")
    ap.add_argument("--out", default="data/atcosim")
    a = ap.parse_args()
    src = Path(a.source) if a.source else None
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download("Jzuluaga/atcosim_corpus", repo_type="dataset"))
    out = Path(a.out)
    for split, name in [("test", "test"), ("train", "pool")]:
        adir = out / "audio" / split
        adir.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out / f"{name}.jsonl", "w") as fo:
            for f in sorted((src / "data").glob(f"{split}-*.parquet")):
                for r in pq.read_table(f).to_pylist():
                    dst = adir / f"{r['id']}.wav"
                    dur = to_wav(r["audio"]["bytes"], dst)
                    text = basic_norm(r["text"])
                    if not 0.5 <= dur <= 30 or not text:
                        continue
                    row = {"id": r["id"], "audio": str(dst.resolve())}
                    if name == "test":  # the pool keeps no transcripts
                        row["text"] = text
                    fo.write(json.dumps(row) + "\n")
                    n += 1
        print(name, n)


if __name__ == "__main__":
    main()
