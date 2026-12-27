# Qwen3-8B-Base: open-start band gates on every MLP layer

Status: **done** (2026-12-27, one H200). Training took 87 minutes.

## Model

- `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
- 36 layers, 12,288 MLP neurons per layer, hidden size 4096.
- Frozen weights in float32, as in the 0.6B run (about 32 GB, fits an 80 GB GPU).
  `--model.matmul-precision high` (TF32 matmuls) is available if time forces it. It is off by default.

## Changes from the 0.6B recipe (`train_mlp_open_w4.yaml`)

All deliberate, asked for by the user.

- **Training text: a 200k-token mix** instead of 80k WikiText-2 + 20k IMDB.
  - Prose 50%: WikiText-2 train 60k, FineWeb-Edu 40k (`HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149`).
  - Code 25%: Python 50k from `prepare_code.py` (CodeParrot clean, HumanEval-filtered).
  - Math 25%: open-web-math 50k (`open-web-math/open-web-math`, revision `fde8ef8d`).
  - IMDB dropped. No extra decontamination beyond `prepare_code.py`'s HumanEval filter.
- **Calibration on the mix**, not WikiText alone: 48k tokens in the same proportions.
  - WikiText-2 14.4k, FineWeb-Edu 9.6k, Python 12k, open-web-math 12k.
  - Training skips exactly these windows (`skip_tokens`), so calibration and training are disjoint.
  - The p5/p95 baseline arm, the start widths and the median fill all come from this calibration.
  - 0.6B used 24k WikiText-2 train tokens.
- **Schedule: 15 epochs instead of 30**, the same 3M token passes. Each schedule keeps its share of the run.
  - Sparsity weight ramp 0 to 4 and window 0.4 to 0.02: first 5 epochs (was 10 of 30).
  - early_batches 4: first 1.5 epochs (was 3 of 30). `early_epochs` now takes fractions, counted in batches.
  - Warmup 0.5 epoch (was 1 of 30), then cosine.
  - A snapshot every epoch (was every 2), so 15 snapshots as before.
- Unchanged: open start, lr 0.005 Adam, median fill, sparsity weight 4, batch 8, micro_batch 2, window 256.

## Held-out sets

- WikiText-2 validation, 24,000 tokens (24,023 positions in the 0.6B run), for comparison with 0.6B.
- Python: 8,000 tokens of CodeParrot valid (`prepare_code.py`; its repos never appear in training).
- Math: 8,000 tokens of open-web-math from a parquet file training never reads (`prepare_mix.py`).
- Arms: intact (reference), fixed p5/p95 band with median fill, learned gate.

## Commands

Everything runs from `qwen3_8b_pipeline.sh` (stages skip when their output exists):

```
bash experiments/qwen3-sentiment-direction/qwen3_8b_pipeline.sh text poles bands smoke   # data, calibration, smoke
bash experiments/qwen3-sentiment-direction/qwen3_8b_pipeline.sh train snapshots heldout edges benchmarks pack
```

- `text`: `prepare_code.py`, `prepare_mix.py`.
- `poles`: `scripts/poles.py --config poles_qwen3_8b.yaml`. `bands`: `start_bands.py --mlp-grid runs/qwen3-8b-poles --no-attention`.
- `train`: `scripts/train_bands.py --config train_mlp_open_w4_qwen3_8b.yaml`.
- `snapshots`: `snapshot_kl.py --mix`. `heldout`: `scripts/ablation.py` on `heldout_{wikitext,python,math}_qwen3_8b.yaml`.
- `edges`: `threshold_histograms.py` on the 8B grid. `benchmarks`: `scripts/benchmarks.py --config benchmarks_qwen3_8b.yaml`.
- On HF Jobs: `hf_job_qwen3_8b.sh` (header has the launch command). Outputs go to the dataset repo `narang99/ranges-runs` under `qwen3-8b/`.

## Compute

- Final run: one local H200. The two attempts below came first.
- Colab, first try at 2026-12-27 08:39:48 UTC.
  - H100: "Backend rejected accelerator", no entitlement on this account.
  - A100: "Service Unavailable" at 08:49:45 and 08:53:22. G4: "Service Unavailable" at about 08:58.
- HF Jobs (`a100-large`, $2.50/hour) was next. Its launch was blocked by the agent's permission check and needs the user's approval.

## Results

Thresholds, snapshots, calibration and start bands: `narang99/ranges-runs`, `qwen3-8b/runs/`. The epoch 1 to 4 snapshots
of the cancelled HF job are at dataset revision `c4e9de33fb499356949a75a0b05bd6f5be5b61ef`.

Training: 2145 batches, 1.45 h, peak 37.4 GB; last batch KL 0.076, kept 11.9%.

**wikitext** (8B: 23916 positions, intact loss 2.376)

| arm | 8B kept | 8B KL | 8B loss change | 0.6B kept | 0.6B KL | 0.6B loss change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| intact | 100% | 0 | 0 | 100% | 0 | 0 |
| fixed p5/p95 | 13.8% | 0.754 | +0.633 | 11.3% | 1.204 | +1.155 |
| learned gate | 12.2% | 0.190 | +0.085 | 9.8% | 0.304 | +0.244 |

**python** (8B: 8028 positions, intact loss 1.421)

| arm | 8B kept | 8B KL | 8B loss change | 0.6B kept | 0.6B KL | 0.6B loss change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| intact | 100% | 0 | 0 | 100% | 0 | 0 |
| fixed p5/p95 | 12.6% | 0.712 | +0.713 | 13.4% | 0.830 | +0.831 |
| learned gate | 10.8% | 0.133 | +0.127 | 10.6% | 0.283 | +0.278 |

**math** (8B: 8065 positions, intact loss 1.496)

| arm | 8B kept | 8B KL | 8B loss change | 0.6B kept | 0.6B KL | 0.6B loss change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| intact | 100% | 0 | 0 | 100% | 0 | 0 |
| fixed p5/p95 | 12.8% | 0.777 | +0.760 | | | |
| learned gate | 11.2% | 0.157 | +0.142 | | | |

| benchmark | 8B intact | 8B p5/p95 | 8B learned | 0.6B intact | 0.6B p5/p95 | 0.6B learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 52.2 | 43.7 | 52.9 | 32.8 | 27.7 | 31.3 |
| ARC-Easy | 82.4 | 76.2 | 81.2 | 64.7 | 57.0 | 63.5 |
| WinoGrande | 73.2 | 60.2 | 70.5 | 60.1 | 49.7 | 56.4 |
| HellaSwag | 58.0 | 51.6 | 53.6 | 39.8 | 33.7 | 35.4 |
| MMLU | 74.8 | 58.9 | 68.3 | 49.3 | 35.0 | 41.0 |
| GSM8K strict | 85.5 | 0.8 | 77.0 | 51.6 | 0.0 | 14.5 |
| HumanEval pass@1 | 75.0 | 30.4 | 63.0 | 45.7 | 10.9 | 26.1 |

### Harder benchmarks

Intact to learned gate. 0.6B uses the seed 0 rerun. Configs: `benchmarks_qwen3_8b_hard_{math,code}.yaml`, `benchmarks_qwen3_06b_hard.yaml`.

| benchmark | 8B | share lost | 0.6B | share lost |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | 56.2 to 42.4 | 25% | 33.2 to 6.6 | 80% |
| MBPP+ | 67.7 to 59.5 | 12% | 42.9 to 19.8 | 54% |
| CRUXEval output | 51.9 to 43.5 | 16% | 26.6 to 18.6 | 30% |
| HumanEval+ | 58.5 to 44.5 | 24% | 23.2 to 12.2 | 47% |
| HumanEval, all 164 | 64.0 to 47.6 | 26% | 28.7 to 14.0 | 51% |

- Multiple choice loses little on either model. Written answers lose more, and far more on 0.6B.
- This is not a pure size comparison. The 8B gate keeps more values and saw code and math in training.

### Intact attention patterns in the gated model

`attention_swap_benchmarks.py`, tables from `attention_swap_compare.py`, outputs in `../qwen3-8b-attention-swap/`.
The patterns come from the intact model on the same text, so this is an upper bound.

| benchmark | intact | gated | gated + intact patterns | gain (paired SEM) |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | 56.2 | 42.4 | 48.2 | +5.8 ± 2.1 |
| MBPP+ | 67.7 | 59.5 | 66.1 | +6.6 ± 1.9 |
| CRUXEval output | 51.9 | 43.5 | 50.1 | +6.6 ± 1.4 |
| GSM8K | 85.5 | 76.2 (rerun) | 81.6 | +5.5 ± 2.7 |
| HumanEval+ | 58.5 | 44.5 | 43.9 | -0.6 ± 3.6 |

- GSM8K, patterns swapped only while the prompt is read: 73.8 (-2.3 ± 3.1). Only while the answer is written: 83.2 (+7.0 ± 2.4).
- The answer-only donor also read the prompt intact, so its patterns may carry a better reading of the question.
- The HumanEval+ prompt/answer split was stopped before it finished.

### Small nudges: `near_gate_flips.py`, `drop_random_neurons.py`

KL from the same model without the nudge, 36 held-out windows (12 each of WikiText, Python, math):

| nudge | 8B gated | 0.6B gated | intact, both |
| --- | ---: | ---: | ---: |
| rounding only (batch of 2 instead of 1) | 0.027 | 0.015 | 0.000 |
| 1 neuron per token, closest to its gate | 0.034 | 0.058 | 0.000 |
| 1 random neuron per token | 0.035 | 0.048 | 0.000 |

- Up to 1,000 near-gate tips per token leave the gated models as far from intact as before (8B 0.166, against 0.169).
- At 10,000 per token on 8B, near-gate neurons move the model less (0.051) than others with the same jump size (0.092).

8B eval with random neurons held at their median. Flips are answers that change between right and wrong:

| dropped | ARC easy intact | flips | ARC easy gated | flips | GSM8K intact | flips | GSM8K gated | flips |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82.4 | | 81.7 | | 85.5 | | 75.4 | |
| 0, rounding only | 82.4 | 0 | 80.7 | 32 | 85.5 | 0 | 77.0 | 30 |
| 1 | 82.4 | 0 | 81.1 | 1 to 38 | 85.2 | 1 | 73.0 | 24 |
| 10 | 82.4 | 0 | 80.8 | 41 to 48 | 85.5 | 0 | 73.4 | 41 |
| 100 | 82.4 | 1 | 80.4 | 38 to 51 | 85.5 | 2 | 75.4 | 38 |
| 1,000 | 82.3 | 10 to 14 | 81.1 | 48 to 56 | 87.9 | 10 | 77.7 | 38 |
| 10,000 | 82.3 | 42 to 50 | 79.5 | 69 to 71 | | | | |

- ARC easy: 1,000 items, mean of 3 random draws. GSM8K: 256 items, 1 draw.
- The gated score shows no clear drop up to 1,000 neurons, but single gated answers are not stable between runs.
- Over the six gated GSM8K runs, 146 questions are always right, 26 always wrong and 84 change (intact: 216, 29, 11).
- Flipped gated answers split from the baseline at a median of the third token (`gsm8k_flip_check.py`).
- Not known: whether gated reasoning is worse on a given route, or the gate only changes which route is taken.

### Commands

```bash
X=experiments/qwen3-sentiment-direction
python scripts/benchmarks.py --config $X/benchmarks_qwen3_8b_hard_math.yaml   # also ..._hard_code, qwen3_06b_hard
python $X/attention_swap_benchmarks.py --config $X/benchmarks_qwen3_8b.yaml --benchmark gsm8k --arm gated_intact_patterns --batch-size 16 --out $X/qwen3-8b-attention-swap
python $X/near_gate_flips.py --config $X/benchmarks_qwen3_8b_hard_code.yaml --out $X/near-gate-flips/qwen3-8b.json
python $X/drop_random_neurons.py --config $X/benchmarks_qwen3_8b.yaml --benchmark arc_easy --model gated --counts 1 10 100 1000 10000 --draws 3 --batch-size 64 --out $X/drop-random-neurons/arc_easy_gated.json
python $X/drop_random_neurons.py --config $X/benchmarks_qwen3_8b.yaml --benchmark gsm8k --model gated --counts 1 10 100 1000 --draws 1 --batch-size 32 --out $X/drop-random-neurons/gsm8k_gated.json
```
