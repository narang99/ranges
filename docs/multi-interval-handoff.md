# Multi-interval learned thresholds handoff

Extend the Qwen3 MLP gate so each neuron can keep activations in its two existing tails and in up to ten bounded intervals. All 36 layers of Qwen3-8B are the default. Seed reproducibility is the main criterion.

## Gate and objective

Learn both tail cutoffs and both endpoints of each bounded interval. Keep a token's activation when it falls in either tail or any bounded interval. Replace the remaining activations with the neuron's fixed calibration median. Overlapping intervals are allowed. Count the union once per token and neuron, and merge overlapping intervals when reporting the learned ranges.

Use the current objective for the first comparison. It adds next-token KL from the intact model and `sparsity_weight × active_share`. Active share is the fraction of real token × neuron cells kept across the selected layers. Start with the baseline weight of 2. The penalty charges for activation mass kept by the union. An interval can collapse or overlap another interval without adding active mass. Measure how often slots collapse or contribute no extra coverage before deciding whether the objective needs an explicit interval cost.

A proposed initialization keeps the existing tail initialization and places ten tiny, nonzero intervals at distinct, deterministic percentiles inside each neuron's replacement band. One can start near the median. Distinct centers place the slots in different activation neighborhoods. Choose widths and a gradient estimator that let a slot open during training and let it become empty. The exact centers, widths, and endpoint parameterization are implementation choices to test.

## Seed stability and comparison

The existing two-tail experiment on layers 28–35 used batch-order seeds 0, 1, and 2 on the same WikiText windows. At a constant learning rate of `0.0003` for 30 epochs, mean pairwise threshold-offset correlation was 0.965, compared with 0.396 at `0.01` for one epoch. Use the lower-rate recipe as a starting point for the all-layer comparison. [Existing seed results](../experiments/learned-thresholds/stability.md)

- Compare the two-tail and multi-interval gates on the same held-out WikiText tokens at matched active share. Record held-out KL, active share, and next-token loss for each seed.
- Keep the model revision, corpus windows, calibration, and interval initialization fixed. Vary the training batch-order seed across 0, 1, and 2.
- Measure seed agreement on the final keep masks for the same intact activations. Report per-neuron pairwise Jaccard for both the full keep mask and the tokens kept only by bounded intervals. Count empty unions separately. Compare merged percentile intervals for channels with meaningful bounded-interval coverage. Raw slot indices can differ across equivalent fits.
- Record merged interval counts and how much additional held-out activation mass the bounded intervals retain beyond the tails. Report how much the results vary by seed even if aggregate KL is similar.

## Existing code

- [Training gate and loss](../src/ranges/learned_bands.py) contains the hard forward gate, straight-through gradients, active-share counter, trainer, and threshold serialization.
- [Hard evaluation gate](../src/ranges/ablation.py) loads the saved cutoffs and applies the same replacement during evaluation. Keep training and evaluation masks in agreement, including on cutoff equality.
- [Configuration](../src/ranges/config.py) and [training entry point](../scripts/train_bands.py) are the places to wire the new mode. Treat the existing two-cutoff artifact as a gate with zero extra intervals so prior runs remain readable.
- Extend the existing [gate tests](../tests/test_learned_bands.py) and [Qwen3 round-trip test](../tests/test_qwen3.py) to cover overlap counted once, empty intervals, gradients for a narrow interval, and saved-gate parity.

## Reproduce the baseline on a fresh machine

Run from the repository root on a CUDA machine. The checked-in configs pin Qwen3-8B and WikiText-2. Previous threshold tensors live under the gitignored `runs/` directory. Rebuild them with the commands below or transfer them from the original machine.

```bash
uv sync --locked --python 3.13
uv run --locked pytest -q

uv run --locked python scripts/poles.py \
  --config experiments/learned-thresholds/poles.yaml \
  --layers.start 0 --run-id qwen3-all-mlp-poles

for seed in 0 1 2; do
  uv run --locked python scripts/train_bands.py \
    --config experiments/learned-thresholds/train_stable.yaml \
    --training.start 0 --seed "$seed" \
    --thresholds runs/qwen3-all-mlp-poles/thresholds.safetensors \
    --run-id "qwen3-all-mlp-stable-seed$seed"
done
```

For evaluation, use the [held-out WikiText configuration](../experiments/learned-thresholds/ablation.yaml) as the starting point. Set the layer range to 0–35 using an exclusive stop of 36, and point each arm to its saved thresholds. Keep the held-out corpus settings fixed across both gate types.
