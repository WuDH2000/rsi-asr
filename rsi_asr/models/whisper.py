"""Whisper backend (transformers). The language is forced; dictionary candidates are given as the
``<|startofprev|>`` prompt (comma-separated, truncated to ``context_max_tokens``). Because ``prompt_ids`` is
shared by a generate call, utterances with context are decoded one at a time."""
from __future__ import annotations

from typing import List, Sequence, Tuple

from ..text.normalize import basic_norm
from .base import ASRBackend, word_scores


def whisper_prompt_ids(candidates: Sequence[str], processor, max_tokens: int) -> List[int]:
    """Prompt token ids for the candidate list; candidates are dropped from the end until it fits."""
    kept = list(candidates)
    while kept:
        ids = list(processor.get_prompt_ids(", ".join(kept)))
        if len(ids) <= max_tokens:
            return ids
        overshoot = len(ids) / max_tokens
        new_len = min(len(kept) - 1, max(1, int(len(kept) / overshoot) - 1))
        if new_len <= 0:
            break
        kept = kept[:new_len]
    return []


class WhisperBackend(ASRBackend):
    def __init__(self, model_path: str, batch_size: int = 16, max_new_tokens: int = 128, language: str = "en",
                 context_max_tokens: int = 190, device: str = "cuda:0", **_):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._bs, self.max_new_tokens, self.language = batch_size, max_new_tokens, language
        self.context_max_tokens, self.device = context_max_tokens, device
        self.proc = WhisperProcessor.from_pretrained(model_path)
        self.tok = self.proc.tokenizer
        self.hf = WhisperForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
        self.hf.generation_config.forced_decoder_ids = None
        self.notimestamps = self.tok.convert_tokens_to_ids("<|notimestamps|>")
        self.eot = self.tok.eos_token_id
        self.max_target = int(getattr(self.hf.config, "max_target_positions", 448))

    @property
    def batch_size(self) -> int:
        return self._bs

    def context_batch_size(self) -> int:
        return 1

    def _text_ids(self, seq) -> Tuple[List[int], List[int]]:
        """Generated text token ids and their positions (after the last <|notimestamps|>)."""
        seq = seq.tolist()
        starts = [j for j, t in enumerate(seq) if t == self.notimestamps]
        ids, pos = [], []
        for j in range((starts[-1] + 1) if starts else 0, len(seq)):
            if seq[j] == self.eot:
                break
            ids.append(seq[j])
            pos.append(j)
        return ids, pos

    def score_batch(self, rows: List[dict], num_samples: int, temperature: float, top_p: float,
                    use_context: bool) -> List[dict]:
        import librosa
        import torch

        if use_context and len(rows) > 1:
            return [x for r in rows for x in self.score_batch([r], num_samples, temperature, top_p, True)]
        wavs = [librosa.load(r["audio"], sr=16000, mono=True)[0] for r in rows]
        feats = self.proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(self.device, torch.bfloat16)
        kw = {"language": self.language, "task": "transcribe", "num_beams": 1}
        plen = 0
        if use_context and rows[0].get("context"):
            ids = whisper_prompt_ids(rows[0]["context"], self.proc, self.context_max_tokens)
            if ids:
                kw["prompt_ids"] = torch.tensor(ids).to(self.device)
                plen = len(ids)
        # the decoder holds at most max_target positions, prompt included
        kw["max_new_tokens"] = max(16, min(self.max_new_tokens, self.max_target - plen - 8))
        with torch.no_grad():
            g = self.hf.generate(feats, do_sample=False, output_scores=True, return_dict_in_generate=True, **kw)
            probs = [torch.softmax(s.float(), -1).max(-1).values.cpu() for s in g.scores]
            smp = (self.hf.generate(feats, do_sample=True, temperature=temperature, top_p=top_p,
                                    num_return_sequences=num_samples, **kw) if num_samples > 0 else None)
        out = []
        for i, r in enumerate(rows):
            seq = g.sequences[i]
            ids, pos = self._text_ids(seq)
            off = seq.shape[0] - len(probs)  # scores exist only for generated steps
            conf = [float(probs[j - off][i]) if 0 <= j - off < len(probs) else 1.0 for j in pos]
            samples = [basic_norm(self.tok.decode(self._text_ids(smp[i * num_samples + k])[0],
                                                  skip_special_tokens=True)).split() for k in range(num_samples)]
            out.append(word_scores(r["id"], self.tok, ids, conf, self.tok.decode(ids, skip_special_tokens=True).strip(),
                                   samples))
        return out
