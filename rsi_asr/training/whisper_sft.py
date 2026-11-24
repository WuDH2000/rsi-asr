"""Fine-tune Whisper on a JSONL manifest (one round of RSI-ASR). Launch with torchrun.

Rows: {"audio": path, "text": target, "mask_spans": [[start, end), ...]}. Decoder sequence per row, matching
greedy decoding with a forced language and no prompt:

    <|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|> text tokens <|endoftext|>

Only the text tokens and <|endoftext|> carry loss; text tokens that overlap a mask span carry none.
The model and processor are saved to <output_dir>/final.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import soundfile as sf
import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

MAX_TARGET = 448


class ManifestDataset(Dataset):
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f if l.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows[i]
        return {"audio": r["audio"], "text": r["text"], "mask_spans": r.get("mask_spans") or []}


class WhisperCollator:
    def __init__(self, processor: WhisperProcessor, language: str):
        self.p, self.tok = processor, processor.tokenizer
        ids = self.tok.convert_tokens_to_ids
        self.prefix = [ids("<|startoftranscript|>"), ids(f"<|{language}|>"), ids("<|transcribe|>"),
                       ids("<|notimestamps|>")]
        self.eot = self.tok.eos_token_id

    def sequence(self, row: Dict[str, Any]):
        enc = self.tok(row["text"], add_special_tokens=False, return_offsets_mapping=True)
        room = MAX_TARGET - len(self.prefix) - 1
        text = list(enc["input_ids"])[:room]
        masked = [k for k, (c0, c1) in enumerate(enc["offset_mapping"][:room])
                  if any(c0 < e and c1 > s for s, e in row["mask_spans"])]
        n_ctx = len(self.prefix)
        return self.prefix + text + [self.eot], n_ctx, [n_ctx + k for k in masked]

    def __call__(self, rows: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audios = []
        for r in rows:
            wav, sr = sf.read(r["audio"], dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            audios.append(wav)
        feats = self.p.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features
        seqs = [self.sequence(r) for r in rows]
        width = max(len(s) - 1 for s, _, _ in seqs)
        dec_in = torch.full((len(rows), width), self.eot, dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        dec_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (seq, n_ctx, masked) in enumerate(seqs):
            inp, tgt = seq[:-1], seq[1:]
            dec_in[i, :len(inp)] = torch.tensor(inp)
            dec_mask[i, :len(inp)] = 1
            lab = torch.tensor(tgt)
            lab[: n_ctx - 1] = -100      # predictions of the prefix tokens
            for j in masked:             # sequence position j is predicted at target index j - 1
                lab[j - 1] = -100
            labels[i, :len(tgt)] = lab
        return {"input_features": feats, "decoder_input_ids": dec_in, "decoder_attention_mask": dec_mask,
                "labels": labels}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.02)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--logging_steps", type=int, default=20)
    ap.add_argument("--language", default="en")
    args = ap.parse_args()

    processor = WhisperProcessor.from_pretrained(args.model_path)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.config.use_cache = False
    model.generation_config.forced_decoder_ids = None
    targs = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1, learning_rate=args.learning_rate, warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="linear", weight_decay=0.01, max_grad_norm=1.0, logging_steps=args.logging_steps,
        logging_first_step=True, save_strategy="no", bf16=True, tf32=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, dataloader_num_workers=args.num_workers,
        remove_unused_columns=False, report_to="none")
    trainer = Trainer(model=model, args=targs, train_dataset=ManifestDataset(args.train_file),
                      data_collator=WhisperCollator(processor, args.language))
    trainer.train()
    if not all(torch.isfinite(w).all() for w in model.parameters()):
        raise RuntimeError("non-finite weights after training (NaN gradients); the model is not saved")
    final = Path(args.output_dir) / "final"
    trainer.save_model(str(final))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(final))


if __name__ == "__main__":
    main()
