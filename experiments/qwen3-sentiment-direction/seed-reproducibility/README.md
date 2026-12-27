# Seed reproducibility of the open-start band gate (Qwen3-0.6B-Base)

Question: do training seeds learn the same band edges, neuron by neuron?

- Gate: two thresholds per MLP neuron (input of `mlp.down_proj`, 3,072 per layer), every layer. Values strictly between
  them are replaced by the neuron's median.
- Recipe (open start): everything kept at step 0, KL + w x kept share with w rising 0 to 4 over 10 epochs, gradient
  window eps 0.4 to 0.02 over 10 epochs, lr 0.005 cosine, 30 epochs, fp32.
- Seeds 0, 1, 2 of that recipe. Seed 0 is `runs/qwen3-0.6b-mlp-open-w4-seed0` (`../train_mlp_open_w4.yaml`).
  Seeds 1 and 2 were rerun here with the identical config except `run_id` and `seed`.
- Comparison: two seeds from a fixed p10/p90 start (`runs/qwen3-0.6b-mlp-p10p90-w0.25-seed{0,1}`).
  That recipe differs: w 0.25, lr 0.003, 15 epochs, fixed window 0.05.

## What the seed controls

- `seed` shuffles the training windows once. Every epoch repeats that batch order (`scripts/train_bands.py`).
- `init_seed` only places interval starts, which this recipe does not use. The open start has no random init:
  both edges start at the median.
- So the seeds differ only in batch order, plus GPU non-determinism.
- Interim runs: seed 0 trained on a Colab T4, seeds 1 and 2 on HF Jobs L4s. Final runs: all three on one H200. Same data, same start bands
  (`runs/qwen3-0.6b-start-bands/mlp.safetensors`, whose p5/p50/p95 equal `runs/qwen3-0.6b-poles` exactly).

## Metric

- Unit: each neuron's width, p95 - p5 from `runs/qwen3-0.6b-poles`. The trainer's lr and window are in this unit.
- Spread of one edge (low and high separately): max - min over the seeds, so |A - B| for two seeds.
- Cumulative share: share of edges with spread <= 0.01, 0.02, 0.05, 0.1, 0.2, 0.5 widths.
  0.02 is the final gradient window of the open start.
- Control: each edge's distance from its own start (median for the open start, p10 / p90 for the fixed start),
  per seed. Edges that barely move agree trivially.
- Continuity with the earlier seed test (archived seeds 1-3, whose threshold files are lost): median sample SD of an
  edge, share of neurons with either edge's SD above 0.1, Pearson of edge offsets from the median per layer and edge.
- The 9 neurons with zero width are left out.

## Commands

```bash
exp=experiments/qwen3-sentiment-direction/seed-reproducibility
# Training + held-out KL, one HF Job (l4x1, 4 h cap) per seed. Inputs from narang99/ranges-runs qwen3-0.6b-seeds/inputs/.
bash $exp/launch_hf_jobs.sh
hf download narang99/ranges-runs --repo-type dataset --include "qwen3-0.6b-seeds/runs/*" --local-dir <dir>
# Analysis, CPU
uv run --with matplotlib python $exp/seed_reproducibility.py --config $exp/seed_reproducibility.yaml
```

- `hf_job_seed.sh` runs `scripts/train_bands.py --config $exp/train_open_w4_seed$SEED.yaml`, then
  `../gate_kl.py --run qwen3-0.6b-mlp-open-w4-seed$SEED` (WikiText-2 validation 24k tokens, IMDB test 10k tokens).
- Outputs: `runs/qwen3-0.6b-mlp-open-w4-seed{1,2}/` (thresholds, snapshots every 2 epochs, `training.json`,
  `heldout.json`), also in narang99/ranges-runs under `qwen3-0.6b-seeds/runs/`.

## Results

### Final: three finished seeds (`h200/`, `seed_reproducibility_h200.yaml`)

- All three ran the full 30 epochs on one H200. Seed 0 is a rerun, because the original T4 seed 0 was not on that machine.
- Files: `narang99/ranges-runs`, `qwen3-0.6b-seeds/runs/qwen3-0.6b-mlp-open-w4-{seed0-h200,seed1,seed2}/`.
- These replaced the epoch 2 to 12 snapshots of the cancelled HF jobs. The old files are at dataset revision
  `c4e9de33fb499356949a75a0b05bd6f5be5b61ef`.

| seed | WikiText KL | WikiText kept | IMDB KL | IMDB kept |
| --- | ---: | ---: | ---: | ---: |
| 0 (rerun) | 0.298 | 9.83% | 0.308 | 9.74% |
| 1 | 0.299 | 9.85% | 0.304 | 9.75% |
| 2 | 0.298 | 9.86% | 0.308 | 9.73% |

- The seeds agree on quality, not on edges. Mean pairwise Pearson is 0.68, median SD is 0.073 widths, and 50.8% of
  neurons have an edge SD above 0.1.
- Only 2.1% of edges agree within 0.02 widths across the three seeds. The median edge moved 0.60 widths from its start.
- This matches the earlier test (Pearson 0.68, median SD 0.073, 50.4% unstable).
- The fixed p10/p90 comparison was not rerun. Its final numbers are in the interim section below.

#### Spread across seeds (share of edges within each spread, in widths)

| comparison | edge | <= 0.01 | <= 0.02 | <= 0.05 | <= 0.1 | <= 0.2 | <= 0.5 | median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open start, seeds 0-1-2 | low | 0.7% | 2.1% | 10.7% | 32.4% | 73.0% | 99.8% | 0.139 |
| open start, seeds 0-1-2 | high | 0.7% | 2.2% | 10.7% | 32.1% | 72.9% | 99.8% | 0.139 |
| open start, seeds 0-1 | low | 7.3% | 14.1% | 32.9% | 58.5% | 87.1% | 99.9% | 0.082 |
| open start, seeds 0-1 | high | 7.3% | 14.0% | 32.8% | 58.2% | 87.0% | 99.9% | 0.082 |
| open start, seeds 0-2 | low | 7.4% | 14.2% | 33.1% | 58.3% | 87.1% | 99.9% | 0.082 |
| open start, seeds 0-2 | high | 7.3% | 14.2% | 32.9% | 58.3% | 87.0% | 99.9% | 0.082 |
| open start, seeds 1-2 | low | 7.3% | 14.1% | 33.2% | 58.3% | 87.1% | 99.9% | 0.082 |
| open start, seeds 1-2 | high | 7.2% | 14.0% | 32.6% | 58.1% | 87.1% | 99.9% | 0.082 |

#### Control: distance of each edge from its start

| comparison | edge | <= 0.01 | <= 0.02 | <= 0.05 | <= 0.1 | <= 0.2 | <= 0.5 | median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open start, seed 0: distance from start | low | 0.0% | 0.0% | 0.0% | 0.1% | 1.4% | 31.6% | 0.598 |
| open start, seed 1: distance from start | low | 0.0% | 0.0% | 0.0% | 0.1% | 1.4% | 31.6% | 0.598 |
| open start, seed 2: distance from start | low | 0.0% | 0.0% | 0.0% | 0.1% | 1.4% | 31.8% | 0.596 |
| open start, seed 0: distance from start | high | 0.0% | 0.0% | 0.0% | 0.1% | 1.3% | 31.9% | 0.596 |
| open start, seed 1: distance from start | high | 0.0% | 0.0% | 0.0% | 0.1% | 1.4% | 31.8% | 0.597 |
| open start, seed 2: distance from start | high | 0.0% | 0.0% | 0.0% | 0.1% | 1.4% | 32.0% | 0.595 |

### Interim: all three seeds at epoch 12 (`interim-epoch12/`, `seed_reproducibility_epoch12.yaml`)

- Epoch 12 is past the sparsity ramp (10 epochs) and the window anneal (eps 0.02 from epoch 10). Seed 0 had
  KL 0.267 at 11.6% kept there; its final is 0.305 at 9.8%.
- Seed 0's snapshot is from `runs/qwen3-0.6b-mlp-open-w4-seed0/snapshots.tgz`, unpacked into `snapshots/`.
- Training logs agree across seeds: seed 1 and seed 2 at step 650 have train KL 0.184 and 0.185, active 13.8% and 14.2%.

Share of edges whose spread across seeds is within each cutoff (widths, p95 - p5):

| comparison | edge | <= 0.01 | <= 0.02 | <= 0.05 | <= 0.1 | <= 0.2 | <= 0.5 | median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open start, seeds 0-1-2 (epoch 12) | low | 0.4% | 1.5% | 8.4% | 27.8% | 69.8% | 99.8% | 0.149 |
| open start, seeds 0-1-2 (epoch 12) | high | 0.4% | 1.4% | 8.3% | 27.7% | 69.8% | 99.9% | 0.150 |
| open start, seeds 0-1 (epoch 12) | low | 6.2% | 12.4% | 29.6% | 54.2% | 85.2% | 99.9% | 0.091 |
| open start, seeds 0-2 (epoch 12) | low | 6.2% | 12.1% | 29.1% | 54.1% | 85.0% | 99.9% | 0.091 |
| open start, seeds 1-2 (epoch 12) | low | 6.4% | 12.9% | 31.2% | 56.6% | 86.9% | 100.0% | 0.086 |
| fixed p10/p90 start, seeds 0-1 (final) | low | 19.8% | 37.0% | 73.2% | 95.8% | 100.0% | 100.0% | 0.029 |
| fixed p10/p90 start, seeds 0-1 (final) | high | 19.7% | 37.0% | 73.2% | 95.5% | 100.0% | 100.0% | 0.029 |

High edges of the open-start pairs match the low edges within 0.5 points (all rows in `interim-epoch12/cumulative_shares.md`).

Control, distance of each edge from its start:

| run | edge | <= 0.01 | <= 0.02 | <= 0.05 | <= 0.1 | <= 0.2 | <= 0.5 | median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open start, each seed (epoch 12), from the median | low / high | 0.0% | 0.0% | 0.0% | 0.2% | 2.0-2.1% | 41.2-41.9% | 0.54 |
| fixed p10/p90 start, each seed, from p10 / p90 | low / high | 14.6-14.8% | 28.6-28.9% | 63.8-63.9% | 92.1-92.3% | 99.6-99.7% | 100.0% | 0.037 |

Continuity with the earlier test (old: Pearson 0.68, median SD 0.073, 50.4% of neurons unstable):

| group | mean pairwise Pearson | median SD (widths) | neurons with an edge SD > 0.1 |
| --- | ---: | ---: | ---: |
| open start, epoch 12 | 0.61 | 0.078 | 55.3% |
| open start, epoch 8 | 0.65 | 0.060 | 30.8% |
| fixed p10/p90 start, final | 0.80 | 0.020 | 1.4% |

Readings (interim, epoch 12):

- Open start: almost no edge agrees within the final window. 1.5% of edges are within 0.02 widths across three seeds,
  12-13% for any pair. Yet every edge moved about 0.54 widths from the median, so the disagreement is real, not a
  side effect of edges that never moved.
- Epoch 12 already reproduces the old final numbers (median SD 0.078 against 0.073). Spread grew from epoch 8 to 12.
- Seed 0 (T4) is no further from seeds 1 and 2 (L4) than they are from each other: median pair spread 0.091 against 0.086.
- Fixed p10/p90 start: seeds agree more (37% within 0.02), but only because edges barely move. The spread curve sits on
  top of the distance-from-start curve (median 0.029 against 0.037). So the fixed start does not show reproducible
  learning either: two seeds disagree by about as much as each moved. That recipe's window was 0.05, not 0.02.
