"""Qwen3-ASR backend (also Qwen3-ASR fine-tunes such as Polyglot-Lion). Dictionary candidates are given as the
system-role context of the chat prompt, as a comma-separated list."""
from __future__ import annotations

from typing import List, Sequence

from ..text.normalize import basic_norm
from ..text.words import strip_prefix_words
from .base import ASRBackend, word_scores

EOS = {151645, 151643}


def qwen_context(candidates: Sequence[str]) -> str:
    return ", ".join(candidates) if candidates else ""


class QwenBackend(ASRBackend):
    def __init__(self, model_path: str, batch_size: int = 16, max_new_tokens: int = 128, device: str = "cuda:0",
                 **_):
        import torch
        from qwen_asr import Qwen3ASRModel

        self._bs, self.max_new_tokens = batch_size, max_new_tokens
        self.m = Qwen3ASRModel.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device,
                                               max_inference_batch_size=batch_size, max_new_tokens=max_new_tokens)
        self.hf, self.proc = self.m.model, self.m.processor
        self.tok = self.proc.tokenizer

    @property
    def batch_size(self) -> int:
        return self._bs

    def score_batch(self, rows: List[dict], num_samples: int, temperature: float, top_p: float,
                    use_context: bool) -> List[dict]:
        import librosa
        import torch

        wavs = [librosa.load(r["audio"], sr=16000, mono=True)[0] for r in rows]
        texts = [self.m._build_text_prompt(context=qwen_context(r.get("context") or []) if use_context else "",
                                           force_language=None) for r in rows]
        inputs = self.proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        inputs = inputs.to(self.hf.device).to(self.hf.dtype)
        plen = inputs["input_ids"].shape[1]
        with torch.no_grad():
            g = self.hf.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, output_scores=True)
            probs = [torch.softmax(s.float(), -1).max(-1).values.cpu() for s in g.scores]
            smp = (self.hf.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                                    temperature=temperature, top_p=top_p, num_return_sequences=num_samples)
                   if num_samples > 0 else None)
        out = []
        for i, r in enumerate(rows):
            ids = []
            for t in g.sequences[i, plen:].tolist():
                if t in EOS:
                    break
                ids.append(t)
            conf = [float(probs[n][i]) for n in range(len(ids))]
            samples = [strip_prefix_words(basic_norm(self.tok.decode(smp.sequences[i * num_samples + k, plen:],
                                                                     skip_special_tokens=True)).split())
                       for k in range(num_samples)]
            out.append(word_scores(r["id"], self.tok, ids, conf, self.tok.decode(ids, skip_special_tokens=True),
                                   samples, strip=strip_prefix_words))
        return out
