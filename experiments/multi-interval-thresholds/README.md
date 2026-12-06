# Multi-interval learned thresholds on Qwen3-8B

Each MLP neuron of layers 28–35 keeps its two learned tails plus up to ten learned bounded pairs.
A cell is kept below `lo`, above `hi`, or strictly inside any pair. Every other cell is replaced by the neuron's calibration median.
The question: do neurons use disjoint activation ranges, and are those ranges reproducible across seeds?
See the [handoff](../../docs/multi-interval-handoff.md) for the design.

## Setup

Everything matches the two-tail stability study in [learned-thresholds](../learned-thresholds/stability.md), except the gate.

- Model: Qwen/Qwen3-8B at `b968826d9c46dd6066d109eabc6255188de91218`, bfloat16.
- Calibration: first 24,000 tokens of shuffled WikiText-2 train. It gives p5, p50, p95 per neuron.
- Training: the next 100,000 tokens. Batch size 8, 81 steps per epoch, 30 epochs, Adam at a constant 0.0003, sparsity weight 2, `eps` 0.05.
- Tails start at p5 and p95. Pair k of 10 starts at a random point in slice k of the p5–p95 band (`init_seed` 0), one gradient window wide.
- Held-out: 24,000 tokens of WikiText-2 validation.
- Hardware: one Colab L4 (24 GB). Each batch of 8 runs as two micro-batches of 4, which gives the same loss and gradient. A pairs run took 1.8 hours and peaked at 19.3 GB.
- The old two-tail numbers came from an H200 with whole batches. The two-tail seed 0 run was redone on the L4 so both gates share hardware.

## Results

### Held-out WikiText-2

| Arm | Active share | KL from intact | Δ next-token loss |
| --- | ---: | ---: | ---: |
| p5/p95 band | 9.91% | 0.1281 | +0.0487 |
| Two-tail seed 0 (L4) | 7.81% | 0.0615 | +0.0196 |
| Pairs seed 0 | 7.58% | 0.0464 | +0.0206 |
| Pairs seed 1 | 7.59% | 0.0461 | +0.0206 |
| Pairs seed 2 | 7.57% | 0.0458 | +0.0190 |

- Pairs lower held-out KL by about 25% at slightly lower active share. The change in next-token loss is about the same.
- The two-tail rerun on the L4 scored KL 0.0615 against 0.0583 on the H200. Compare the gates on the same hardware only.

### Seed agreement

Seeds 0, 1, and 2 share the starting pairs and differ only in batch order. Jaccard is per neuron, on held-out tokens.

- **Full keep mask:** mean 0.94 for every seed pair, against 0.87 between the two-tail and pairs gates.
- **Cells kept only by pairs:** most neurons keep few or none. Where both seeds keep at least 1% of held-out tokens through pairs (about 6,000 neurons, 6%), mean Jaccard is 0.65.
- **By range width** (seeds 0 and 1, band units, gaps under 0.02 band widths merged):

  | Seed-0 range width (band widths) | Ranges | Found in seed 1 | Median overlap Jaccard |
  | --- | ---: | ---: | ---: |
  | 0.005–0.02 | 14,254 | 37% | 0.00 |
  | 0.02–0.05 | 7,116 | 77% | 0.30 |
  | 0.05–0.1 | 3,965 | 87% | 0.54 |
  | 0.1–0.2 | 1,837 | 88% | 0.65 |
  | > 0.2 | 570 | 84% | 0.71 |

- 0.05 band widths is about 3 to 4 percentile points (approximate, from p5/p50/p95).

### Where the ranges sit

- **Mostly near the band edges.** On held-out percentiles, about 107,000 of seed 0's ranges (any width, unmerged) are centered below p10 or above p90. About 50 sit between p40 and p60.
- **Disjoint ranges are a minority.** With gaps under 0.02 band widths merged and ranges within 0.02 of a tail folded into it, 10.7% of neurons have one or more ranges and 2.5% have two or more.
- **Multi-island neurons exist.** Neurons with three or more ranges each at least 0.05 band widths wide: 82 of 98,304.
  - Layer 29 neuron 5007 keeps about p15–22, p25–29, and p34–40 in seed 0 and about p15–21, p26–30, and p34–40 in seed 1. The two-tail gate instead keeps everything below about p11.
- **Pairs push the tails out.** Median tail offset is ±0.085 band widths with pairs and ±0.062 without.
- **Open pairs.** About 85% of pairs end closed. Most open pairs are narrow: the 90th-percentile width is 0.001 band widths.

### p75 readout

Neurons whose two-tail `hi` sits below their held-out p75: 81 of 98,304, 53 of them in layer 35.
In layer 35, the pairs seeds raised `hi` above the two-tail `hi` for 52–53 of the 53 neurons. Each seed kept a range above the two-tail `hi` for 21 of them.

## Next

- Cosine learning-rate decay, seeds 0 and 1: does it stabilize narrow ranges?
- A percentile grid from calibration (`percentile_step`), for exact percentiles.
- Domain runs (for example bio and code) with a shared calibration. Compare only ranges at least about 0.05 band widths wide and present in every seed.

## Files

- `train.yaml`, `train_cosine.yaml`: pairs runs. Override `--seed`, `--init-seed`, `--run-id`, and `--training.micro-batch 4` on an L4.
- `eval.yaml`, `eval_cosine.yaml`: held-out scoring. `compare.yaml`: seed agreement and the p75 readout. `poles_grid.yaml`: calibration with the grid.
- `neuron_table.py`: per-neuron and per-range tables in exact percentiles. `plot_neurons.py`: sorted activations with kept ranges.
- `results/`: held-out eval, comparison, and every run's training log.
- Thresholds are under the gitignored `runs/colab/unpacked/runs/`.

## Commands

```bash
uv run python scripts/poles.py --config experiments/learned-thresholds/poles.yaml
for seed in 0 1 2; do
  uv run python scripts/train_bands.py --config experiments/multi-interval-thresholds/train.yaml \
    --training.micro-batch 4 --seed "$seed" --init-seed 0 --run-id "qwen3-pairs-seed$seed-init0"
done
uv run python scripts/train_bands.py --config experiments/learned-thresholds/train_stable.yaml \
  --training.micro-batch 4 --seed 0 --run-id qwen3-stable-seed0
uv run python scripts/ablation.py --config experiments/multi-interval-thresholds/eval.yaml
uv run python scripts/compare_gates.py --config experiments/multi-interval-thresholds/compare.yaml
```
