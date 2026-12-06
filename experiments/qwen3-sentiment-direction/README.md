# Sentiment direction in the intact and gated Qwen3-0.6B-Base

Question: does a gate learned on general text keep the model's own sentiment representation, or does the gated model
carry sentiment along a different direction?

- Gate: two-tail thresholds learned jointly for both writers of every layer.
  - MLP writer: the input of `mlp.down_proj` (3072 units per layer).
  - Attention writer: the input of `self_attn.o_proj` (2048 channels per layer).
  - Values strictly inside (lo, hi) are replaced by the calibration median.
- Objective: KL(intact || gated) + 2 x the kept share of cells over both writers.
- Direction: the difference in means of the residual stream between positive and negative SST-2 sentences.
- Data never seen by the gate: SST-2 for the direction; WikiText-2 validation and IMDB test for held-out KL.

## Commands

Run from the repository root on one CUDA GPU (a T4 here).

```bash
exp=experiments/qwen3-sentiment-direction
python $exp/prepare_text.py                                     # balanced IMDB JSONL in runs/
python scripts/poles.py --config $exp/attention_poles.yaml      # attention p5/p50/p95 + percentile grid
python scripts/train_bands.py --config $exp/train_joint.yaml    # joint MLP + attention gate
python $exp/heldout_kl.py                                       # heldout_kl.md
python $exp/direction.py                                        # direction.md
```

- MLP poles: `runs/qwen3-0.6b-poles` (reused). Attention poles: `runs/qwen3-0.6b-attention-poles`.
- Gate: `runs/qwen3-0.6b-joint-seed0/{thresholds,attention_thresholds}.safetensors`. All on S3 under the same names.
- Model `Qwen/Qwen3-0.6B-Base`, float32. WikiText-2 revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
  IMDB (`stanfordnlp/imdb`) and SST-2 (`stanfordnlp/sst2`) at their Hub heads on 2026-12-06. Seed 0 throughout.

## Results

Filled in below once the runs finish.
