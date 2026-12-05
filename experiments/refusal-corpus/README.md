# Learned thresholds on the refusal-direction corpus

Use the published [refusal-direction data splits](https://github.com/andyrdt/refusal_direction/tree/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits) and reproduce the sample used by `refusal-qwen3-atlas/refusal_qwen3.yaml` in `emotion-neurons`. Sort and deduplicate each pool, then draw 128 training prompts and 32 validation prompts per category using seed 42. Format them with the Qwen3 chat template with thinking disabled.

Fit MLP bands in Qwen3-8B layers 28–35 for 30 epochs at a constant learning rate of `0.0003` with batch-order seed 0. Use the original [WikiText-calibrated starting bands and medians](../learned-thresholds/README.md) so the fit changes the training corpus while starting from the same activations. The loss matches intact next-token distributions at every real prompt token and penalizes active share.

The prompt corpus contains 6,277 rendered training tokens per epoch. The prompt fit takes 960 optimizer steps, and the WikiText comparison takes 2,430.

Compare with the fixed p5/p95 band and the 30-epoch WikiText fit. Score KL on held-out chat prompts, including the post-instruction template positions and the final position. Also score next-token loss and KL on held-out WikiText-2.

After running the calibration and 30-epoch seed-0 fit from the [WikiText experiment](../learned-thresholds/README.md), run from the repository root.

```bash
uv run python experiments/refusal-corpus/run.py --config experiments/refusal-corpus/experiment.yaml
```

[Report](report.md) · [Metrics and dataset checksums](metrics.json)
