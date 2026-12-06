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
- **By range width** in exact calibration percentiles (seeds 0 and 1, gaps under 0.25 points merged, tail-adjacent ranges folded into the tail):

  | Seed-0 range width (percentile points) | Ranges | Found in seed 1 | Median overlap Jaccard |
  | --- | ---: | ---: | ---: |
  | 0.1–0.5 | 16,698 | 42% | 0.00 |
  | 0.5–1 | 4,690 | 81% | 0.40 |
  | 1–2 | 3,033 | 88% | 0.55 |
  | 2–5 | 1,783 | 89% | 0.66 |
  | ≥ 5 | 763 | 85% | 0.75 |

- In band units, 0.05 band widths is a median of 0.95 percentile points. An earlier estimate of 3 to 4 points assumed activations spread evenly between p5, p50, and p95. They do not: most neurons have a flat middle and steep edges.

### Where the ranges sit

Percentiles are exact, from a 0.5-point grid of the same calibration text (`poles_grid.yaml`).

- **Tails move out.** Median `lo` and `hi` are p3.6 and p96.4 with pairs, against p4.0 and p96.0 for the two-tail gate.
- **Real ranges are few.** About 5,570 ranges at least 1 point wide sit on about 4,160 neurons (4.2%). About 1,000 neurons (1.0%) have two or more. The roughly 108,000 other ranges are slivers under 0.25 points.
- **They sit just inside the tails.** Ranges at least 0.5 points wide, by center: p5–10: 3,739, p10–20: 1,046, p20–40: 265, **p40–60: 3**, p60–80: 296, p80–90: 1,165, p90–95: 3,720.
- **Neurons with a flat middle** keep islands at the steep edges. [Plot](plots/multi_island_neurons.png)
  - Layer 29 neuron 5007 keeps p5.8–6.5, p6.9–7.4, and p8.3–10.3 in seed 0, and p5.8–6.4, p7.0–7.6, and p8.3–10.2 in seed 1.
- **Neurons with spread-out activations** show the split that an open tail hides. About 275 neurons have a range at least 1 point wide centered in p20–40 or p60–80 that seed 1 overlaps. Most are in layer 35. [Plot](plots/inward_ranges.png)
  - Layer 35 neuron 8724: the two-tail gate keeps everything above p65. Both seeds keep p58–92 and above p95, replacing p92–95. Both also replace p40–58.
  - Layer 35 neuron 3006: the two-tail gate keeps below p32 and above p82. Both seeds keep p67–93 and above p95 instead.
- **Open pairs.** About 85% of pairs end closed. Most open pairs are narrow: the 90th-percentile width is 0.001 band widths.

### p75 readout

Neurons whose two-tail `hi` sits below their held-out p75: 81 of 98,304, 53 of them in layer 35.
In layer 35, the pairs seeds raised `hi` above the two-tail `hi` for 52–53 of the 53 neurons. Each seed kept a range above the two-tail `hi` for 21 of them.

## Next

- Cosine learning-rate decay, seeds 0 and 1: does it stabilize narrow ranges?
- A percentile grid from calibration (`percentile_step`), for exact percentiles.
- Domain runs (for example bio and code) with the shared calibration grid. Compare only ranges at least about 1 percentile point wide and present in every seed.
- The pair slots start evenly in activation value, so few start in the flat middle where most tokens sit. Slicing the band by percentile instead would test whether middle ranges are absent or just never tried.

## Files

- `train.yaml`, `train_cosine.yaml`: pairs runs. Override `--seed`, `--init-seed`, `--run-id`, and `--training.micro-batch 4` on an L4.
- `eval.yaml`, `eval_cosine.yaml`: held-out scoring. `compare.yaml`: seed agreement and the p75 readout. `poles_grid.yaml`: calibration with the grid.
- `neuron_table.py`: per-neuron and per-range tables in exact percentiles (`runs/analysis/*.parquet`). `summarize_ranges.py`: the summaries above. `plot_neurons.py`: sorted activations with kept ranges.
- `results/`: held-out eval, comparison, range summary, and every run's training log. `plots/`: neuron plots.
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
uv run python scripts/poles.py --config experiments/multi-interval-thresholds/poles_grid.yaml
R=runs  # where the run folders are
uv run python experiments/multi-interval-thresholds/neuron_table.py --grid $R/qwen3-poles-grid/percentiles.safetensors \
  --run "pairs seed 0=$R/qwen3-pairs-seed0-init0/thresholds.safetensors" \
  --run "pairs seed 1=$R/qwen3-pairs-seed1-init0/thresholds.safetensors" \
  --run "pairs seed 2=$R/qwen3-pairs-seed2-init0/thresholds.safetensors" \
  --run "two-tail seed 0=$R/qwen3-stable-seed0/thresholds.safetensors" --out runs/analysis
uv run python experiments/multi-interval-thresholds/summarize_ranges.py --tables runs/analysis \
  --first "pairs seed 0" --second "pairs seed 1"
```
