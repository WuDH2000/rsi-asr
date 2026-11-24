# RSI-ASR

Official code for the paper "Listen, Look Up, Learn: Towards Recursively Self-Improving Automatic Speech
Recognition".

Recursive self-improvement of automatic speech recognition models from **unlabelled speech** and a **domain
dictionary** (a plain list of domain words and names). No transcripts of the target domain are used.

Each round runs three stages on a random subset of the unlabelled pool:

1. **Listen** – the model transcribes the audio and flags words that are likely wrong: low confidence, disagreement
   between sampled decodes, or words that are rare in general English and absent from the dictionary.
2. **Look Up** – for each flagged word, dictionary entries that are close in pronunciation (eSpeak phonemes) and
   spelling are retrieved and given to the model as context; the model decodes the audio again. A correction is
   accepted only if it replaces flagged words and the model is confident in the new words (self-verification).
3. **Learn** – the model is fine-tuned on its own transcripts with the accepted corrections applied; flagged words
   that were not corrected are masked from the loss.

The fine-tuned model runs the next round, so each round improves both the model and the pseudo-labels it produces.
The loop stops when fewer than 2% of the sampled utterances receive an accepted correction, or after 15 rounds.
At test time the model is used on its own, without the dictionary.

Supported models: Qwen3-ASR (and fine-tunes with the same architecture, e.g. Polyglot-Lion) and Whisper.

## Installation

The environment we tested, built from scratch with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/WuDH2000/rsi-asr.git rsi-asr && cd rsi-asr
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128   # PyTorch first, CUDA 12.8 build
uv pip install -e ".[data,dev]"   # rsi-asr; data: pyarrow for the recipes; dev: pytest
```

This installs transformers 4.57.6 (pinned by `qwen-asr`). eSpeak NG is provided by `espeakng-loader`; no system
package is needed. Training is launched with `torchrun` on the GPUs of one node.

PyTorch 2.11 is not supported: with it, bf16 fine-tuning of Qwen3-ASR produces NaN gradients after a few
steps and the model is destroyed. Other PyTorch versions below 2.11 have not been tested.

## Quick start

Prepare three files:

| file | content |
|---|---|
| `pool.jsonl` | unlabelled speech, one `{"id": ..., "audio": "/path/to/16k.wav"}` per line |
| `dictionary.txt` | one dictionary entry (word or short phrase) per line |
| `test.jsonl` (optional) | `{"id", "audio", "text"}`, used only to report WER after each round |

Write a config (all other settings default to those of the paper, see `rsi_asr/config.py`):

```yaml
output_dir: exp/my-domain
num_gpus: 4
model:
  backend: qwen                  # qwen | whisper
  path: Qwen/Qwen3-ASR-1.7B
data:
  pool: data/my-domain/pool.jsonl
  dictionary: data/my-domain/dictionary.txt
  test: data/my-domain/test.jsonl
loop:
  sample_size: 100000            # utterances per round
```

and run

```bash
rsi-asr run --config my-domain.yaml
rsi-asr run --config my-domain.yaml -o loop.max_rounds=5 -o learn.learning_rate=1e-5   # overrides
```

The loop stops by itself. Before training round t, the current model θ_{t-1} labels the round's sample; if fewer
than 2% of the sampled utterances receive an accepted correction (rho_t < `loop.stop_rho`, default 0.02), round t
is not trained and θ_{t-1} is the final model. Otherwise it stops after `loop.max_rounds` (default 15). No test
data are used for stopping. The run can be interrupted and restarted with the same command; finished steps are not
repeated. The final model is printed at the end and recorded in `exp/my-domain/state.json` (`model`, with
`final_round` and `stop_reason`). Only the latest round is kept on disk:
once round t is finished, the data, model and test predictions of earlier rounds are deleted, so disk usage does
not grow with the number of rounds (`state.json` keeps the statistics and test scores of every round).

If you have in-domain text that is not paired with the pool audio, a dictionary can be built from it:

```bash
rsi-asr build-dictionary --text domain_text.jsonl --out dictionary.txt   # 1-3-word n-grams, >= 3 occurrences
```

## Other commands

```bash
# decode a test set with any model, without or with the dictionary (the Listen + Look Up stages at test time).
# --config is the same file as for `rsi-asr run`: it gives the backend, the dictionary and the Listen / Look Up
# settings, so test-time decoding with the dictionary follows the rule used in training; --model replaces model.path.
rsi-asr transcribe --config my-domain.yaml --model <model> --input test.jsonl --out_dir out/plain
rsi-asr transcribe --config my-domain.yaml --model <model> --input test.jsonl --out_dir out/dict --with_dictionary

# WER and domain-word error rate (B-WER), with a paired bootstrap against a baseline.
# --baseline is optional: predictions of another system; with it, the relative change of WER and B-WER is reported
# with a 95% confidence interval.
rsi-asr score --test test.jsonl --pred out/plain/predictions.jsonl --baseline out/base/predictions.jsonl \
    --normalizer number --dictionary dictionary.txt

# reduce forgetting of general speech at inference time: interpolate with the original weights (WiSE-FT)
rsi-asr interpolate --adapted <final model> --original Qwen/Qwen3-ASR-1.7B --lam 0.5 --out exp/my-domain/interp
```

Scoring normalisers: `basic` (lower case, no punctuation), `number` (numbers scored by value, one digit per
token; used for NSC), `atc` (digits spelled out; used for ATCOSIM). Domain words are reference words that occur in
the dictionary and have a wordfreq Zipf frequency below 3.5.

## Recipes

The two domains of the paper, with configs for Qwen3-ASR-1.7B, Qwen3-ASR-0.6B, Polyglot-Lion-1.7B and
Whisper-large-v3:

| recipe | domain | pool | dictionary |
|---|---|---|---|
| `recipes/nsc` | Singapore English, NSC Part 2 read speech | 2.32M utterances | 51,262 n-grams of 150k in-domain transcripts not paired with the pool |
| `recipes/atcosim` | air-traffic control, ATCOSIM | 7,603 utterances | 85,526 entries from public aviation registries (OpenFlights, OurAirports, ICAO alphabet) |

```bash
NSC_SOURCE=/path/to/MERaLiON/Multitask-National-Speech-Corpus-v1 bash recipes/nsc/run.sh qwen3-asr-1.7b
bash recipes/atcosim/run.sh whisper-large-v3
```

Stage 0 prepares the data, stage 1 runs the loop, stage 2 interpolates the final model with the original model.
NSC is distributed by IMDA Singapore; access to the Hugging Face copy must be requested. `recipes/nsc/ids` lists
the utterance ids of the test set, of the dictionary text and of the pool (in the order that fixes each round's
sample).

### Reproducing the main results

One run of stage 1 gives one row of Table 1 of the paper. After the loop stops, the original and the final model
are decoded on the test set without and with the dictionary, and the WER of the final model is compared with that
of the original model + dictionary by a paired bootstrap (2,000 resamples, 95% interval). The results are written
to `exp/<domain>/<model>/summary.json`:

```
original, original + dictionary, RSI-ASR, RSI-ASR + dictionary   WER and domain-word error rate
RSI-ASR vs original + dictionary                                 relative WER change and its 95% interval
final_round, stop_reason                                         round selected by the stopping rule
```

The per-round test WER and rho_t (Fig. 2) are in `state.json`. Test WER of the paper (%):

| domain | model | original | original + dict. | RSI-ASR | RSI-ASR + dict. |
|---|---|---|---|---|---|
| NSC | Qwen3-ASR-1.7B | 22.53 | 19.14 | 13.99 | 13.86 |
| NSC | Qwen3-ASR-0.6B | 27.25 | 24.18 | 18.42 | 17.94 |
| NSC | Polyglot-Lion-1.7B | 24.44 | 21.99 | 16.69 | 16.45 |
| NSC | Whisper-large-v3 | 28.54 | 25.61 | 17.54 | 17.06 |
| ATCOSIM | Qwen3-ASR-1.7B | 23.04 | 22.31 | 18.70 | 19.04 |
| ATCOSIM | Qwen3-ASR-0.6B | 32.06 | 31.55 | 24.66 | 25.19 |
| ATCOSIM | Polyglot-Lion-1.7B | 29.68 | 29.57 | 19.33 | 19.30 |
| ATCOSIM | Whisper-large-v3 | 21.44 | 20.44 | 13.42 | 13.95 |

Expect small differences from these numbers. Fine-tuning in bf16 on GPUs is not bit-exact, so the stopping rule
can select a neighbouring round. The ATCOSIM dictionary is downloaded from the current versions of OpenFlights
and OurAirports, which change over time. A reproduction of ATCOSIM / Qwen3-ASR-1.7B with this repository (2 GPUs,
3.5 hours) stopped after round 11 instead of 12 and reached 18.59 (paper 18.70); its dictionary had 85,525
entries, of which about 30 differ from the paper's.

## Outputs

```
exp/<run>/
  config.yaml, state.json          resolved config; current model, rho_t and test scores of every round
  summary.json                     original / final model without and with the dictionary, bootstrap
  dictionary_phonemes.json         eSpeak phone strings of the dictionary (cache)
  rounds/round_XX/                 (latest round only)
    sample.jsonl                   S_t
    listen/merged.jsonl            initial hypotheses with per-word confidence and disagreement
    redecode/merged.jsonl          re-decoded hypotheses (utterances with candidates)
    train.jsonl                    pseudo-labels with loss masks
    stats.json                     flagged words, verified corrections, rho_t
  models/round_XX/final            the latest fine-tuned model
  eval/round_XX/predictions.jsonl  test predictions of the latest model (if data.test is set)
  eval/round_00/, eval/*_with_dictionary/   test predictions used by summary.json
```

## Repository layout

```
rsi_asr/
  pipeline/      listen.py, lookup.py, learn.py (the three stages), round.py, loop.py (recursion, stopping),
                 evaluate.py, scorer.py
  models/        Qwen3-ASR and Whisper backends: decoding with context, word confidence and disagreement
  dictionary/    dictionary loading and n-gram construction, eSpeak phonemes, candidate retrieval
  training/      fine-tuning scripts with loss masks (Qwen3-ASR, Whisper) and the torchrun launcher
  metrics/       WER, domain-word error rate, paired bootstrap
  text/          normalisers, token/word alignment, transfer of corrections onto the raw transcript
  workers/       single-GPU decoding worker
  tools/         weight interpolation
  config.py, cli.py
recipes/         data preparation, configs and run scripts for NSC and ATCOSIM
tests/           unit tests (no GPU needed): python -m pytest tests
```

## License

Apache License 2.0. `rsi_asr/training/qwen_sft.py` is adapted from the Qwen3-ASR fine-tuning script
(Copyright 2026 The Alibaba Qwen team, Apache-2.0).
