"""Experiment configuration (YAML). Defaults are the settings used in the paper."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional


def _coerce(value, default):
    """Cast a YAML value to the type of the field's default (YAML reads "1e-5" as a string)."""
    if value is None or default is None or isinstance(default, str):
        return value
    if isinstance(default, bool):
        return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")
    if isinstance(default, (int, float)) and isinstance(value, str):
        return type(default)(float(value)) if isinstance(default, int) else float(value)
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    return value


@dataclass
class ModelConfig:
    backend: str = "qwen"                 # qwen | whisper
    path: str = "Qwen/Qwen3-ASR-1.7B"     # initial model (theta_0)
    language: str = "en"                  # forced language (whisper)


@dataclass
class DataConfig:
    pool: str = ""                        # unlabelled speech: JSONL with "id" and "audio"
    dictionary: str = ""                  # domain dictionary: .txt (one entry per line) or .json
    test: Optional[str] = None            # optional labelled test set ("id", "audio", "text") for monitoring
    normalizer: str = "basic"             # scoring normaliser of the test set: basic | number | atc


@dataclass
class ListenConfig:
    num_samples: int = 4                  # K sampled decodes for the disagreement u
    temperature: float = 0.8
    top_p: float = 0.95
    confidence_scale: float = 0.5         # uncertainty s = max((1 - c) / confidence_scale, u / disagreement_scale);
    disagreement_scale: float = 0.5       # a word is flagged if s >= 1
    oov_zipf: float = 3.0                 # also flag words absent from the dictionary with Zipf frequency < 3
    oov_min_letters: int = 3
    max_new_tokens: int = 128
    batch_size: int = 16


@dataclass
class LookupConfig:
    phone_threshold: float = 55           # minimum pronunciation similarity (0-100)
    spell_threshold: float = 40           # minimum spelling similarity (0-100)
    per_word: int = 8                     # candidates per flagged word
    per_utterance: int = 15               # candidates per utterance
    context_max_tokens: int = 190         # whisper prompt budget


@dataclass
class LearnConfig:
    learning_rate: float = 2e-5
    epochs: float = 1.0
    batch_size_per_gpu: int = 8           # effective batch = batch_size_per_gpu x num_gpus (32 in the paper)
    warmup_ratio: float = 0.02
    num_workers: int = 4


@dataclass
class LoopConfig:
    max_rounds: int = 15
    sample_size: int = 100000             # utterances sampled from the pool per round (with replacement across rounds)
    seed: int = 1000                      # round t samples with random.Random(seed + t)
    stop_rho: float = 0.02                # stop before fine-tuning when rho_t < stop_rho
    eval_each_round: bool = True          # decode the test set after every round (monitoring only)
    eval_with_dictionary: bool = True     # after the loop, also decode the test set with the dictionary


@dataclass
class Config:
    output_dir: str = "exp/run"
    num_gpus: int = 4
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    listen: ListenConfig = field(default_factory=ListenConfig)
    lookup: LookupConfig = field(default_factory=LookupConfig)
    learn: LearnConfig = field(default_factory=LearnConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)

    @classmethod
    def load(cls, path, overrides=()) -> "Config":
        """Read a YAML file; ``overrides`` are "section.key=value" strings (YAML-parsed values)."""
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        for item in overrides:
            key, _, value = item.partition("=")
            node = raw
            *parents, leaf = key.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(value)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        cfg = cls()
        for f in fields(cls):
            if f.name not in raw:
                continue
            cur = getattr(cfg, f.name)
            if hasattr(cur, "__dataclass_fields__"):
                section = raw[f.name] or {}
                if not isinstance(section, dict):
                    raise ValueError(f"section {f.name!r} must be a mapping")
                unknown = set(section) - {x.name for x in fields(cur)}
                if unknown:
                    raise ValueError(f"unknown keys in section {f.name!r}: {sorted(unknown)}")
                vals = asdict(cur)
                for k, v in section.items():
                    vals[k] = _coerce(v, vals[k])
                setattr(cfg, f.name, type(cur)(**vals))
            else:
                setattr(cfg, f.name, _coerce(raw[f.name], getattr(cfg, f.name)))
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
