# Harmful-only and harmless-only threshold fits

Fit two sets of MLP bands for Qwen3-8B. Each fit uses all 36 layers and trains on one category from the [refusal-direction corpus](../refusal-corpus/README.md). Both use the same WikiText p5/p95 starting bands and p50 replacements. Each fit uses 128 prompts, batch-order seed 0, a constant learning rate of `0.0003`, and 30 epochs.

Score both fits and the fixed p5/p95 band on the two held-out prompt categories and on held-out WikiText. For the slice comparison, record intact activations that one fit retains and the other replaces. Rank upper and lower slices by frequency on the matching training category. Evaluate those slices on held-out instruction tokens and WikiText. The per-channel quantile files from the all-layer range analysis were reused for this run.

Run from the repository root with a CUDA GPU and `curl`. The first command builds the all-layer calibration if the artifact is missing.

```bash
uv run python scripts/poles.py --config experiments/learned-thresholds/poles.yaml \
  --run-id qwen3-all-mlp-poles --layers.start 0
uv run python experiments/refusal-corpus-split/run.py --config experiments/refusal-corpus-split/experiment.yaml
```

The fitted thresholds and training traces are under `runs/qwen3-refusal-corpus-split/`, with a subdirectory for each category.

[Held-out metrics](report.md) · [Newly retained slices](slices.md) · [Token examples](examples.json)

[Largest learned band changes](largest-range-changes.tsv) ranks the top 200 channels across all 36 layers by the absolute difference in band width between the two fits.
