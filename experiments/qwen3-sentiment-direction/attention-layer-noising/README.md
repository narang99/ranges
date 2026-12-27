# Attention-layer noising on GSM8K

Which layers' attention patterns break the intact model's maths answers when they come from the gated model?

- Intact model: Qwen3-0.6B-Base (revision `da87bfb6`), fp32.
- Gated model: the same weights with the open-start band gate `qwen3-0.6b-mlp-open-w4-seed0` on all 28 layers.
  It keeps 9.8% of MLP values and fills the rest with the median.
- Noising arm `Lk`: the intact model runs, and in layer k all 16 heads take the gated model's softmax weights.
  This happens at every prompt and generated token. Values still come from the intact model.
  The gated model reads the same text as the arm at every step, so its patterns belong to that text.
- References: `intact` (no patch), `all` (all 28 layers patched, as in 12-24.6), `gated` (the gated model answers).
- Problems: the 132 GSM8K problems the intact model solved in `qwen3-0.6b-open-benchmarks`.
  Same 5-shot prompts (256 test items, seed 0), greedy decoding, 256 new tokens, strict `#### N` answer.
  An answer counts as right when it matches the intact model's saved answer.

## Commands

```
CONFIG=experiments/qwen3-sentiment-direction/attention-layer-noising/config.yaml
RUN="python experiments/qwen3-sentiment-direction/attention-layer-noising/run.py --config $CONFIG"
# noise check: four arms at decoding batch 4
$RUN --mode generate --tag noise-chunk4 --arms intact all L2 L14 --chunk-size 4
# main: 31 arms at decoding batch 8, then teacher forcing at batch 4
$RUN --mode generate
$RUN --mode teacher
# noise check of the teacher pass: four arms at batch 1
$RUN --mode teacher --tag noise-chunk4 --arms intact all L2 L14 --teacher-chunk-size 1
# tables, results.json and the plot (no model needed; reads runs/attention-layer-noising/)
python experiments/qwen3-sentiment-direction/attention-layer-noising/analyze.py
```

- Ran on a Colab T4 (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), torch 2.14.1+cu130, transformers 5.24.1.
- The gate file is gitignored. It was uploaded to the VM (sha1 `a30eb022a37361614af991e70de8ff3ecc02e4cc`).
- Raw outputs: `runs/attention-layer-noising/<tag>/{generate,teacher}.jsonl` (gitignored).
  Each line holds one (problem, arm), with the reply or the answer log-probability.

## How batching is kept out of the result

The earlier head search failed partly because one swap read differently in a batch and alone (12-25.8).
The 12-24.6 baseline also changed from 28 to 21 of 132 with a different batch size.

- One problem at a time. A batch holds several arms of the same problem, so every row has the same length.
  There is no padding.
- Every prompt pass runs at batch size 1. The intact model reads the prompt once per arm, and the cache is copied into a row.
  Only decoding steps are batched.
- Attention is the eager maths with heads grouped by key head (`src/ranges/attention_patching.py`).
  It matches the library's eager attention to float rounding (tested).
- Noise check: the same four arms (`intact`, `all`, `L2`, `L14`) at decoding batch 4 instead of 8.
  L2 and L14 were picked before any result.

RESULTS_PLACEHOLDER
