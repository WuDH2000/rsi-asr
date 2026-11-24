"""RSI-ASR: recursive self-improvement of ASR models from unlabelled speech and a domain dictionary.

Each round runs three stages on a random subset of the unlabelled pool:

* Listen  (:mod:`rsi_asr.pipeline.listen`): transcribe and flag words that are likely wrong;
* Look Up (:mod:`rsi_asr.pipeline.lookup`): retrieve dictionary candidates for flagged words, re-decode
  with them as context and keep only self-verified corrections;
* Learn   (:mod:`rsi_asr.pipeline.learn`): fine-tune on the corrected pseudo-labels, with flagged but
  uncorrected words masked from the loss.

The fine-tuned model runs the next round (:mod:`rsi_asr.pipeline.loop`), which stops when fewer than 2% of
the sampled utterances receive an accepted correction.
"""

__version__ = "0.1.0"
