# Multi-interval learned thresholds handoff

## Goal

Find out whether an MLP neuron of Qwen3-8B uses disjoint activation ranges, and whether those ranges differ between datasets.

- Example: in the two-tail run, a neuron whose upper threshold opened down to p75 may really use two ranges, such as p75–p85 and above p95.
- First test: on narrow text, does a small disjoint range open besides the top range?
- Final goal: learn thresholds separately on two datasets (for example bio and code) and pinpoint ranges that differ between them.
- A difference between datasets only counts if it is larger than the difference between seeds on the same dataset. That is why seed stability comes first.

## Gate

Each neuron has two unbounded tails and ten bounded pairs.

- **Kept:** a token's activation passes through unchanged when it is below `lo`, above `hi`, or strictly inside any pair.
- **Replaced:** every other activation is set to the neuron's fixed calibration median.
- Pairs may overlap. The union is counted once per token and neuron.
- An unneeded pair should close and keep nothing. Closed pairs are the expected outcome where a neuron has no structure.
- Merge overlapping pairs when reporting the learned ranges.

### Parameterization

- Store each pair as a center and a half-width, both in units of the neuron's p5–p95 width. Keep the tails as today's `lo` and `hi` offsets.
- After each optimizer step, clamp every half-width to be at least 0.
- At half-width 0 the pair keeps nothing, because the test is strict.
- **Why:** with raw endpoints, a pair whose lower end passes its upper end by more than half a gradient window gets exactly zero gradient and never reopens. With the clamp, a closed pair keeps its gradient window around its center and can reopen when tokens near it become useful.
- Log how many pairs sit at half-width 0 and how many reopen during training.

### How a pair learns

- The keep test is a step, so it has no gradient. As in the current gate, each endpoint gets a straight-through gradient from tokens within half a window of it.
- The window is `eps × (p95 − p5)`. The default `eps` is 0.05.
- A pair only learns from tokens near its endpoints. It can open, close, or drift, but it cannot jump across the band to a range it never sees.
- A pair narrower than the window hears nearly the same tokens at both endpoints. It can then only grow or shrink in place, not slide.
- So placement decides what can be found. See initialization below.

### Initialization

- Start the tails at each neuron's p5 and p95. Never start from a trained run.
- Split each neuron's p5–p95 band into ten equal slices. Place one pair center at a uniformly random point inside each slice.
- Start each pair one window wide. With `eps = 0.05`, a pair plus the window around it covers about one slice, so the ten pairs together watch the whole band from step one.
- Draw the centers from a new `init_seed`, separate from the existing batch-order `seed`. Varying each alone shows whether instability comes from data order or from where pairs start.
- A pair that starts near the median should close. Keeping a value close to its replacement changes almost nothing, and the sparsity term pushes it shut.

## Objective

- Keep the current loss: next-token KL from the intact model plus `sparsity_weight × active_share`, with weight 2.
- Active share is the fraction of real token × neuron cells kept across the trained layers. It counts the union of tails and pairs.
- Do not match active share between gates. Report KL, active share, and next-token loss side by side.

## Open design question: an open tail hides a split

- When the upper tail has opened down to p75, a pair inside that region changes nothing, so it gets zero gradient.
- A split such as p75–p85 plus above p95 can only appear if the tail climbs back while a pair holds the lower piece. The objective gives no direct push toward that.
- Starting every run from p5/p95 lets pairs claim a region before the tail grows over it. This may not be enough.
- **Readout:** take the neurons whose upper threshold fell below p75 in the two-tail run. Check whether the multi-interval run splits that region.
- If it rarely does, consider letting pairs carve replaced holes inside a tail. Decide after the first runs.

## Runs

### Two-tail arm

The last-eight-layer two-tail runs already exist: `qwen3-stable-seed0`, `-seed1`, and `-seed2`.

- They start at p5/p95 on layers 28–35, with a constant learning rate of `0.0003` for 30 epochs.
- Mean pairwise threshold-offset correlation across batch-order seeds was 0.965. [Seed results](../experiments/learned-thresholds/stability.md)
- Their held-out KL, active share, and loss are recorded there.
- The threshold files are gitignored under `runs/`. On a fresh machine, retrain at least seed 0 for the p75 readout.

### Multi-interval arm

Same model revision, training windows, calibration, layers, learning rate, and epochs as the two-tail arm.

| Run | Batch-order `seed` | `init_seed` |
| --- | ---: | ---: |
| 1 | 0 | 0 |
| 2 | 1 | 0 |
| 3 | 2 | 0 |
| 4 | 0 | 1 |
| 5 | 0 | 2 |

Runs 1–3 vary only batch order. Runs 1, 4, and 5 vary only pair placement.

### What to record

- Held-out WikiText KL, active share, and next-token loss for every run.
- Per-neuron pairwise Jaccard of the final keep masks on the same intact activations. Report it for the full mask and for tokens kept only by pairs. Count neurons where both masks are empty separately.
- Merged ranges per neuron, in percentile units. Compare these across runs, not raw pair indices, since equivalent fits can number pairs differently.
- Count of merged ranges per neuron, and how much held-out activation mass the pairs keep beyond the tails.
- Share of pairs closed at the end, and how many closed and later reopened.
- The p75 readout from the open design question.

### Later: dataset comparison

- Calibrate once on a shared corpus, so starting tails, medians, and slices are the same for both datasets. Otherwise calibration alone creates differences.
- Train on each dataset separately. The datasets are not chosen yet.
- Compare merged ranges between datasets against the seed-to-seed spread from the runs above.

## Compute plan

Use an A100 on Colab. An L4 (24 GB) is too small: Qwen3-8B weights alone take about 16.4 GB, and the recorded 8-layer run peaked at 22.4 GB.

Memory estimate at batch size 8, from that one recorded run:

| Piece | Estimate |
| --- | ---: |
| Model weights | ~16.4 GB |
| Output log-probs and their gradient | ~3.7 GB |
| Saved activations per trained layer | ~0.3 GB |
| Last 8 layers | ~23 GB |
| All 36 layers | ~31 GB |

All 36 layers should fit on a 40 GB A100. Drop to batch size 4 if they do not.

Time estimate, as upper bounds: the recorded 42 seconds for 81 steps includes model loading.

- Last 8 layers, 30 epochs: about 1–1.5 hours per run.
- All 36 layers, 30 epochs: about 2 hours per run, since backprop runs through the whole model.

Order of work:

1. **Smoke test.** Multi-interval gate, layers 28–35, one epoch. Read `peak_memory_gb` and seconds per step from `training.json`.
2. **Last 8 layers.** The five multi-interval runs above, plus retraining two-tail seed 0 on a fresh machine. About 6–9 hours. Run each as its own Colab job, so a disconnect loses only one run.
3. **All 36 layers.** New runs for both gates once the last-eight-layer results are clear. Calibrate with `--layers.start 0` first.

## Existing code

- [Training gate and loss](../src/ranges/learned_bands.py) has the hard forward gate, straight-through gradients, active-share counter, trainer, and threshold serialization.
- [Hard evaluation gate](../src/ranges/ablation.py) loads saved cutoffs and applies the same replacement during evaluation. Keep training and evaluation masks in agreement, including on equality at a cutoff.
- [Configuration](../src/ranges/config.py) and the [training entry point](../scripts/train_bands.py) are where to add the pair count and `init_seed`.
- Treat an existing two-cutoff artifact as a gate with zero pairs, so prior runs stay readable.
- Extend the [gate tests](../tests/test_learned_bands.py) and the [Qwen3 round-trip test](../tests/test_qwen3.py) to cover:
  - overlap counted once;
  - a closed pair keeps nothing;
  - a closed pair next to useful tokens gets a gradient that opens it;
  - gradients for a pair narrower than the window;
  - training and saved-gate parity.

## Commands

Run from the repository root on a CUDA machine. The checked-in configs pin Qwen3-8B and WikiText-2. Threshold tensors live under the gitignored `runs/` directory.

```bash
uv sync --locked --python 3.13
uv run --locked pytest -q

# Calibration for layers 28–35 (p5, p50, p95 per neuron).
uv run --locked python scripts/poles.py --config experiments/learned-thresholds/poles.yaml

# Two-tail arm, seed 0, on a fresh machine.
uv run --locked python scripts/train_bands.py \
  --config experiments/learned-thresholds/train_stable.yaml \
  --seed 0 --run-id qwen3-stable-seed0
```

The multi-interval runs need the new options, so their commands do not exist yet.
For evaluation, start from the [held-out WikiText configuration](../experiments/learned-thresholds/ablation.yaml). Point each arm at its saved thresholds and keep the held-out corpus fixed across arms.
