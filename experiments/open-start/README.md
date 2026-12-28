# Open start: two learned thresholds per neuron

The main experiment of the post, on Qwen3-0.6B-Base.

- **Model:** Qwen3-0.6B-Base, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, float32.
- **Gated:** the 3,072 neurons that enter `mlp.down_proj`, in all 28 layers.
- **Gate:** a value strictly between a neuron's thresholds is replaced by the neuron's median.
- **Loss:** KL(intact || gated) per token, plus the sparsity weight times the share of values kept.

## The recipe

- **Every value is kept at step 0.** Both thresholds start at the median, so the first step is the intact model.
- The sparsity weight rises from 0 to 4 over 10 of 30 epochs.
- A threshold only gets a gradient from values close to it. That window starts at 0.4 of the neuron's p5 to p95 width and
  shrinks to 0.02 over 10 epochs.
- Adam at 0.005 with a cosine decay and one warmup epoch. The first 3 epochs average 4 batches per step.
- **Never continue from trained thresholds.** Few values lie near them, so they hardly move (see
  [EXPERIMENTS.md](../../EXPERIMENTS.md#closed-start-losses)).

| Data | Source | Tokens |
| --- | --- | ---: |
| Calibration | WikiText-2 train | 24,000 |
| Training | WikiText-2 train, after the calibration text | 80,000 |
| Training | IMDB train, balanced by label | 20,000 |
| Held out | WikiText-2 validation | 24,000 |
| Held out | IMDB test, balanced by label | 10,000 |
| Held out | CodeParrot Python, nothing shared with HumanEval | 24,000 |

## Commands

```
python scripts/poles.py --config experiments/open-start/poles.yaml
python scripts/prepare_text.py
python scripts/train_bands.py --config experiments/open-start/train.yaml        # 85 minutes on an L4, sharing it
python scripts/heldout.py --config experiments/open-start/heldout.yaml          # needs the trained map too
python scripts/heldout.py --config experiments/open-start/heldout_snapshots.yaml
python scripts/benchmarks.py --config experiments/open-start/benchmarks.yaml
python scripts/benchmarks.py --config experiments/open-start/benchmarks_top_k.yaml
```

The trained map comes from [experiments/trained-map](../trained-map/README.md). Results are in `results/`, one folder per
config.

## Held-out KL

Nats per next-token position. Positions: 24,023 WikiText, 10,090 IMDB, 23,990 Python.
The training text has no code.

| | WikiText KL | Kept | IMDB KL | Kept | Python KL | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed p5/p95 band | 1.205 | 11.3% | 0.975 | 11.4% | 0.793 | 13.5% |
| **Learned band** | 0.303 | 9.8% | 0.307 | 9.7% | 0.291 | 10.6% |
| Top 300 per token, others 0 | 1.257 | 9.8% | 1.176 | 9.8% | 0.687 | 9.8% |
| Top 300 per token, others at the median | 0.635 | 9.8% | 0.605 | 9.8% | 0.535 | 9.8% |
| Top 300 + trained map | 0.255 | 9.8% | 0.268 | 9.8% | 0.380 | 9.8% |

- The learned band has a quarter of the KL of the fixed band, and keeps fewer values.
- The trained map has a lower KL on prose. The learned band has a lower KL on Python, where it also keeps more values.

### Along the training run

| | WikiText KL | Kept | IMDB KL | Kept | Python KL | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 2 | 0.029 | 45.9% | 0.027 | 45.3% | 0.020 | 47.2% |
| Epoch 4 | 0.115 | 22.9% | 0.115 | 22.6% | 0.094 | 24.3% |
| Epoch 6 | 0.169 | 17.2% | 0.166 | 17.0% | 0.144 | 18.3% |
| Epoch 8 | 0.209 | 14.3% | 0.212 | 14.2% | 0.187 | 15.4% |
| Epoch 10 | 0.243 | 12.6% | 0.246 | 12.5% | 0.225 | 13.6% |
| Epoch 12 | 0.266 | 11.7% | 0.264 | 11.6% | 0.246 | 12.5% |
| Epoch 20 | 0.297 | 10.1% | 0.301 | 10.0% | 0.280 | 10.9% |
| Epoch 30 | 0.303 | 9.8% | 0.307 | 9.7% | 0.291 | 10.6% |

- One run traces KL against kept share. The last 10 epochs change little.
- Snapshots before epoch 10 are taken while the sparsity weight still rises. They are reference points, not settled gates.

## Benchmarks

Problems solved on the same items, one seed. From `results/benchmarks` and `results/benchmarks-top-k`
(`scripts/post_tables.py` writes the same table to `post/numbers.md`).

| Benchmark | Items | Intact | Fixed p5/p95 | Learned band | Top-300 + trained map |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC easy | 1,000 | 647 | 575 | 610 | 634 |
| ARC challenge | 1,000 | 328 | 279 | 307 | 291 |
| WinoGrande | 1,000 | 601 | 489 | 569 | 562 |
| HellaSwag | 1,000 | 398 | 344 | 354 | 342 |
| MMLU | 1,000 | 493 | 339 | 404 | 368 |
| GSM8K | 256 | 132 | 3 | 28 | 18 |
| MATH-500 | 500 | 166 | 5 | 31 | 23 |
| MBPP+ | 378 | 161 | 19 | 82 | 52 |
| CRUXEval | 800 | 213 | 24 | 149 | 158 |
| HumanEval+ | 164 | 38 | 10 | 20 | 11 |
| HumanEval, first 92 | 92 | 42 | 11 | 20 | 14 |

- Multiple choice: the learned band keeps 82% (MMLU) to 95% (WinoGrande) of the intact count, at 9.8% of values kept.
- Written answers lose most: GSM8K 132 to 28, MATH-500 166 to 31.
- The trained map keeps less than the learned band on 9 of 11 benchmarks. It keeps more on ARC easy (634 against 610)
  and CRUXEval (158 against 149).
- The top-300 arm with median fill solves 12 of the first 92 HumanEval problems (`results/benchmarks-top-k`).

## Limits

- One seed for every benchmark. Three more seeds reach the same KL (0.300 to 0.302, `exp/open-start-seeds`), but their
  single thresholds differ. Do not read meaning into one neuron from one seed.
- Rerun noise is not small. With another batch size, the same gate solved only 12 of 28 GSM8K problems it had solved
  before. Compare totals, not single answers.
