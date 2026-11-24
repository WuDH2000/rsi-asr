"""ASR backends. Each backend decodes a batch of utterances (optionally with dictionary candidates as context)
and returns, per utterance, the greedy hypothesis with per-word confidence and sampling disagreement."""

BACKENDS = ("qwen", "whisper")


def load_backend(name: str, model_path: str, **kw):
    if name == "qwen":
        from .qwen import QwenBackend
        return QwenBackend(model_path, **kw)
    if name == "whisper":
        from .whisper import WhisperBackend
        return WhisperBackend(model_path, **kw)
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
