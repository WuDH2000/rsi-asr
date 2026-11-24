"""Weight interpolation between an adapted model and its original model (WiSE-FT, Wortsman et al. 2022):

    theta = lam * theta_adapted + (1 - lam) * theta_original

for every tensor of the adapted checkpoint. It reduces forgetting of general speech at inference time without
retraining (lam = 0.5 in the paper). Non-weight files (config, tokenizer, processor) are copied from the adapted
checkpoint.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path


def _tensor_files(model_dir: Path) -> dict:
    from safetensors import safe_open

    where = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                where[k] = f
    if not where:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    return where


def interpolate(adapted: str, original: str, lam: float, out: str) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(adapted), Path(out)
    if not Path(original).is_dir():  # a Hugging Face model id
        from huggingface_hub import snapshot_download
        original = snapshot_download(original)
    dst.mkdir(parents=True, exist_ok=True)
    orig = _tensor_files(Path(original))
    for shard, keys in _group(_tensor_files(src)).items():
        mixed = {}
        with safe_open(str(shard), "pt") as h:
            meta = h.metadata()
            for k in keys:
                x = h.get_tensor(k)
                if k not in orig:
                    raise KeyError(f"tensor {k} of the adapted model is missing from the original model")
                with safe_open(str(orig[k]), "pt") as g:
                    y = g.get_tensor(k)
                if x.shape != y.shape:
                    raise ValueError(f"shape mismatch for {k}: {tuple(x.shape)} vs {tuple(y.shape)}")
                mixed[k] = (lam * x.float() + (1 - lam) * y.float()).to(x.dtype) if x.is_floating_point() else x
        save_file(mixed, str(dst / shard.name), metadata=meta or {"format": "pt"})
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("trainer_state.json", "training_args.bin"):
            shutil.copy(f, dst / f.name)
    (dst / "interpolation.json").write_text(json.dumps({"adapted": adapted, "original": original, "lam": lam},
                                                       indent=1))


def _group(where: dict) -> dict:
    out = {}
    for k, f in where.items():
        out.setdefault(f, []).append(k)
    return out
