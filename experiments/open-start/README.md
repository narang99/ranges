# Open start: two learned thresholds per neuron

- **Model:** Qwen3-0.6B-Base, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, float32.
- **Gated:** the 3,072 neurons that enter `mlp.down_proj`, in all 28 layers.
- **Gate:** a value strictly between a neuron's thresholds is replaced by the neuron's median.
- **Loss:** KL(intact || gated) per token, plus the sparsity weight times the share of values kept.

## The recipe

- **Every value is kept at step 0.** Both thresholds start at the median, so the first step is the intact model.
- The sparsity weight rises from 0 to 4 over 10 of 30 epochs.
- A threshold only gets a gradient from values close to it. That window starts at 0.4 of the neuron's p5 to p95 width and shrinks to
  0.02 over 10 epochs.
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
uv run python scripts/poles.py --config experiments/open-start/poles.yaml          # or fetch it from S3
uv run python scripts/prepare_text.py
uv run python scripts/train_bands.py --config experiments/open-start/train.yaml    # 111 minutes on a T4
uv run python scripts/heldout.py --config experiments/open-start/heldout.yaml
uv run python scripts/heldout.py --config experiments/open-start/heldout_snapshots.yaml
uv run python scripts/benchmarks.py --config experiments/open-start/benchmarks.yaml
uv run python scripts/benchmarks.py --config experiments/open-start/benchmarks_snapshots.yaml
```

- The calibration and the trained gate with its snapshots are on S3 (`ranges.env`). Unpack `snapshots.tgz` inside its run folder.
- HumanEval runs code that the model wrote. Use a throwaway machine.

## Held-out KL

Nats per next-token position. Training text has no code.

| | WikiText KL | Kept | IMDB KL | Kept | Python KL | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed p5/p95 band | 1.197 | 11.3% | 0.984 | 11.4% | 0.833 | 13.3% |
| **Open start** | 0.299 | 9.8% | 0.304 | 9.7% | 0.283 | 10.6% |
| Top 300 per token, others 0 | 1.247 | 9.8% | 1.176 | 9.8% | 0.687 | 9.8% |
| Top 300 per token, others at the median | 0.638 | 9.8% | 0.604 | 9.8% | 0.543 | 9.8% |

- The learned gate has a quarter of the KL of the fixed band, and keeps fewer values.
- It also has the lowest KL on Python.

### Along the training run

| | WikiText KL | Kept | IMDB KL | Kept | Python KL | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 2 | 0.028 | 45.8% | 0.028 | 45.1% | 0.019 | 46.9% |
| Epoch 4 | 0.109 | 23.0% | 0.115 | 22.5% | 0.088 | 24.2% |
| Epoch 6 | 0.164 | 17.2% | 0.170 | 16.9% | 0.141 | 18.2% |
| Epoch 8 | 0.206 | 14.3% | 0.208 | 14.2% | 0.182 | 15.3% |
| Epoch 10 | 0.240 | 12.6% | 0.249 | 12.4% | 0.219 | 13.5% |
| Epoch 12 | 0.263 | 11.7% | 0.267 | 11.5% | 0.240 | 12.5% |
| Epoch 20 | 0.293 | 10.1% | 0.302 | 10.0% | 0.273 | 10.9% |
| Epoch 30 | 0.299 | 9.8% | 0.304 | 9.7% | 0.283 | 10.6% |

- One run traces KL against kept share. The last 10 epochs change little.
- All 15 snapshots are in `heldout-snapshots/heldout.json`.

### Two samples of WikiText

- These numbers come from 23,916 WikiText positions, scored with the locked environment on an L4.
- The runs of 2026-12-24 scored another sample of 24,023 positions. The same gate has KL 0.304 there, and p5/p95 has 1.204.
- `EXPERIMENTS.md` uses the numbers recorded with each experiment, so do not mix them with this table.
- The code from before the refactor gives the same sample and p5/p95 KL as this code when both run in the same environment.

## Benchmarks

Accuracy in percent. The change from the intact model has a paired 95% interval over items.

| | Items | Intact | p5/p95 | Open start | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval, first problems | 92 | 45.7 | 10.9 | 26.1 | -19.6 ± 9.2 |
| GSM8K, strict | 256 | 51.6 | 0.0 | 14.5 | -37.1 ± 6.8 |
| MMLU | 1,000 | 49.3 | 35.0 | 41.0 | -8.3 ± 3.6 |
| HellaSwag | 1,000 | 39.8 | 33.7 | 35.4 | -4.4 ± 1.6 |
| WinoGrande | 1,000 | 60.1 | 49.7 | 56.4 | -3.7 ± 3.4 |
| ARC-Easy | 1,000 | 64.7 | 57.0 | 63.5 | -1.2 ± 2.6 |
| ARC-Challenge | 1,000 | 32.8 | 27.7 | 31.3 | -1.5 ± 2.5 |

- Multiple choice mostly survives. Long answers do not.
- Lost answers are mostly fluent text that drops a detail of the question. Endless repetition is a minority.

### More kept values, better answers

| Gate | Kept | HumanEval | GSM8K |
| --- | ---: | ---: | ---: |
| Epoch 6 | 17.2% | 29.3 | 28.1 |
| Epoch 8 | 14.3% | 27.2 | 21.1 |
| Epoch 12 | 11.6% | 21.7 | 18.0 |
| Epoch 30 | 9.8% | 26.1 | 14.5 |

- GSM8K follows the kept share. **Compare a new gate with the snapshot that keeps the same share**, not with the final gate.
- Snapshots before epoch 10 are taken while the sparsity weight still rises. They are reference points, not settled gates.

## Limits

- One seed for every benchmark. Three more seeds reach the same KL (0.300 to 0.302), but their single thresholds differ. Do not read
  meaning into one neuron from one seed.
- The intervals leave out rerun noise. With another batch size, the same gate solved only 12 of 28 GSM8K problems it had solved before.
- Few items: 92 HumanEval problems give about ± 9 points.

## Files

- `benchmarks/`, `benchmarks-epoch6-8/`, `benchmarks-epoch12/`: scores and every reply.
  - They were made at tag `exp/open-start-benchmarks`. The configs saved inside use the paths of that tag.
  - `benchmarks/` also holds the ten-interval gate (`open 10 intervals`), which this code does not load.
- `heldout/`, `heldout-snapshots/`: the numbers above, one entry per corpus and gate.
