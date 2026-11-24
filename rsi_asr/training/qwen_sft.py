# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for RSI-ASR from the official Qwen3-ASR fine-tuning script (finetuning/qwen3_asr_sft.py):
# per-row loss masks (``mask_spans``), no evaluation/early stopping/LoRA, the final model is saved to
# <output_dir>/final with the files needed for inference.
"""Fine-tune Qwen3-ASR on a JSONL manifest (one round of RSI-ASR). Launch with torchrun.

Rows: {"audio": path, "text": target in the model's output format, "mask_spans": [[start, end), ...]}.
Tokens of ``text`` that overlap a mask span carry no loss.
"""
import argparse
import json
import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List

import librosa
import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModel, AutoProcessor, GenerationConfig, Trainer, TrainingArguments

from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)

INFERENCE_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
                   "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.json",
                   "merges.txt", "vocab.json"]


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError("Cannot patch forward: model has no `.thinker.forward`.")

    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None,
                labels=None, **kwargs):
        return self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features,
                                    feature_attention_mask=feature_attention_mask, labels=labels, **kwargs)

    cls.forward = forward
    cls._forward_patched = True


class JsonlASRDataset(Dataset):
    """Random-access JSONL dataset."""

    def __init__(self, path: str, processor: Any):
        self.path, self.processor = path, processor
        self.offsets: List[int] = []
        self._file, self._file_pid = None, None
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)

    def __len__(self) -> int:
        return len(self.offsets)

    def _stream(self):
        if self._file is None or self._file_pid != os.getpid():
            if self._file is not None:
                self._file.close()
            self._file, self._file_pid = open(self.path, "rb"), os.getpid()
        return self._file

    def __getitem__(self, index: int) -> Dict[str, Any]:
        f = self._stream()
        f.seek(self.offsets[index])
        ex = json.loads(f.readline())
        prefix_msgs = [{"role": "system", "content": ex.get("prompt", "")},
                       {"role": "user", "content": [{"type": "audio", "audio": None}]}]
        prefix_text = self.processor.apply_chat_template([prefix_msgs], add_generation_prompt=True, tokenize=False)[0]
        return {"audio": ex["audio"], "target": ex["text"], "prefix_text": prefix_text,
                "mask_spans": ex.get("mask_spans") or []}


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        eos = self.processor.tokenizer.eos_token or ""
        audios = [librosa.load(f["audio"], sr=self.sampling_rate, mono=True)[0] for f in features]
        full = self.processor(text=[p + t + eos for p, t in zip(prefix_texts, targets)], audio=audios,
                              return_tensors="pt", padding=True, truncation=False)
        prefix = self.processor(text=prefix_texts, audio=audios, return_tensors="pt", padding=True, truncation=False)
        labels = full["input_ids"].clone()
        for i, pl in enumerate(prefix["attention_mask"].sum(dim=1).tolist()):
            labels[i, :pl] = -100
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        # loss mask: target tokens overlapping a mask span (flagged, uncorrected words) get no loss
        tok = self.processor.tokenizer
        for i, f in enumerate(features):
            if not f["mask_spans"]:
                continue
            enc = tok(targets[i], add_special_tokens=False, return_offsets_mapping=True)
            pos = [j for j in range(labels.shape[1]) if labels[i, j] != -100]
            n = len(enc["input_ids"])
            if len(pos) < n or [int(full["input_ids"][i, j]) for j in pos[:n]] != list(enc["input_ids"]):
                continue  # tokenisation mismatch: keep the full loss for this row
            for k, (a, b) in enumerate(enc["offset_mapping"]):
                if any(a < e and b > s for s, e in f["mask_spans"]):
                    labels[i, pos[k]] = -100
        full["labels"] = labels
        return full


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        dtype = getattr(self.model, "dtype", None)
        if dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=dtype)
        return inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True)
    p.add_argument("--train_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.02)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--logging_steps", type=int, default=20)
    args = p.parse_args()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModel.from_pretrained(args.model_path, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                                      device_map=None)
    processor = AutoProcessor.from_pretrained(args.model_path, fix_mistral_regex=True)
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)

    targs = TrainingArguments(
        output_dir=args.output_dir, per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=1,
        learning_rate=args.learning_rate, num_train_epochs=args.epochs, lr_scheduler_type="linear",
        warmup_ratio=args.warmup_ratio, logging_steps=args.logging_steps, dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True, dataloader_persistent_workers=args.num_workers > 0,
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None, save_strategy="no", bf16=use_bf16,
        fp16=not use_bf16, ddp_find_unused_parameters=False, remove_unused_columns=False, report_to="none")
    trainer = CastFloatInputsTrainer(model=model, args=targs, train_dataset=JsonlASRDataset(args.train_file, processor),
                                     data_collator=DataCollatorForQwen3ASRFinetuning(processor=processor),
                                     tokenizer=processor.tokenizer)
    trainer.train()
    if not all(torch.isfinite(w).all() for w in model.parameters()):
        raise RuntimeError("non-finite weights after training (NaN gradients); the model is not saved")
    final = os.path.join(args.output_dir, "final")
    trainer.save_model(final)
    if trainer.is_world_process_zero():
        src_dir = args.model_path
        if not os.path.isdir(src_dir):  # a Hugging Face model id
            from huggingface_hub import snapshot_download
            src_dir = snapshot_download(args.model_path)
        for fn in INFERENCE_FILES:
            src = os.path.join(src_dir, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(final, fn))


if __name__ == "__main__":
    main()
