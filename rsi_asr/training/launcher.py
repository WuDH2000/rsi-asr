"""Launch one round of fine-tuning with torchrun and return the path of the trained model."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ..config import LearnConfig

TRAINERS = {"qwen": "rsi_asr.training.qwen_sft", "whisper": "rsi_asr.training.whisper_sft"}


def train_round(backend: str, init_model: str, manifest: Path, out_dir: Path, cfg: LearnConfig, num_gpus: int,
                language: str = "en") -> str:
    """Fine-tune ``init_model`` on ``manifest`` (rows: audio, text, mask_spans); the model is saved to
    ``out_dir/final``. A finished round (``out_dir/DONE``) is not trained again."""
    out_dir = Path(out_dir)
    done = out_dir / "DONE"
    if done.is_file():
        return done.read_text().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    torchrun = str(Path(sys.executable).with_name("torchrun"))
    cmd = [torchrun, "--standalone", f"--nproc_per_node={num_gpus}", "-m", TRAINERS[backend],
           "--model_path", init_model, "--train_file", str(manifest), "--output_dir", str(out_dir),
           "--batch_size", str(cfg.batch_size_per_gpu), "--learning_rate", str(cfg.learning_rate),
           "--epochs", str(cfg.epochs), "--warmup_ratio", str(cfg.warmup_ratio), "--num_workers", str(cfg.num_workers)]
    if backend == "whisper":
        cmd += ["--language", language]
    with open(out_dir / "train.log", "a") as logf:
        if subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT) != 0:
            raise RuntimeError(f"training failed, see {out_dir / 'train.log'}")
    final = out_dir / "final"
    if not (final / "config.json").is_file():
        raise RuntimeError(f"training finished but {final} has no model")
    done.write_text(str(final))
    return str(final)
