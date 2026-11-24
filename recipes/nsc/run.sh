#!/usr/bin/env bash
# RSI-ASR on Singapore English (NSC Part 2).
#   bash recipes/nsc/run.sh <model> [stage]
#   model: qwen3-asr-1.7b | qwen3-asr-0.6b | polyglot-lion-1.7b | whisper-large-v3   (configs in recipes/nsc/conf)
#   stage 0: prepare data (needs NSC_SOURCE = local snapshot of MERaLiON/Multitask-National-Speech-Corpus-v1)
#   stage 1: run the recursive loop; at the end, the original and final model are evaluated without and with the
#            dictionary (one row of Table 1 of the paper: $exp/summary.json)
#   stage 2: weight interpolation of the final model with the original model (lambda = 0.5)
set -euo pipefail
model=${1:-qwen3-asr-1.7b}
stage=${2:-0}
cd "$(dirname "$0")/../.."
conf=recipes/nsc/conf/$model.yaml
exp=exp/nsc/$model

if [ "$stage" -le 0 ] && [ ! -f data/nsc/pool.jsonl ]; then
  python recipes/nsc/prepare_data.py --source "${NSC_SOURCE:?set NSC_SOURCE to the dataset snapshot}" --out data/nsc
fi
if [ "$stage" -le 1 ]; then
  rsi-asr run --config "$conf"
fi
if [ "$stage" -le 2 ]; then
  final=$(python -c "import json; s=json.load(open('$exp/state.json')); print(s['model'])")
  orig=$(python -c "import yaml; print(yaml.safe_load(open('$conf'))['model']['path'])")
  rsi-asr interpolate --adapted "$final" --original "$orig" --lam 0.5 --out "$exp/interpolated_0.5"
fi
