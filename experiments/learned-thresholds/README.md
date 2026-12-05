# Learned thresholds on Qwen3-8B

Fit lower and upper activation thresholds independently for each MLP neuron in layers 28–35 of Qwen3-8B.
This follows the original experiment's last-eight-layer setting.
Replace activations strictly inside the band with their calibration median.
Freeze the model and minimize KL from its intact predictions plus twice the fraction of active cells.
Initialize the learned bands at each neuron's 5th and 95th percentiles.

Calibration and training use consecutive windows of the same shuffled WikiText-2 train split.
They have token budgets of 24,000 and 100,000 respectively.
Held-out next-token evaluation uses a separate 24,000-token sample from the validation split.
Compare the learned bands with fixed p5/p95 bands and with the intact model.
Benchmark settings and sample sizes are in [benchmarks.yaml](benchmarks.yaml).
The recorded run used one NVIDIA H200 NVL with bfloat16 model weights.

Run from the repository root on a CUDA GPU.

```bash
uv sync
uv run python scripts/poles.py --config experiments/learned-thresholds/poles.yaml
uv run python scripts/train_bands.py --config experiments/learned-thresholds/train.yaml
cp runs/qwen3-trained/training.json experiments/learned-thresholds/training.json
uv run python scripts/ablation.py --config experiments/learned-thresholds/ablation.yaml
uv run python scripts/benchmarks.py --config experiments/learned-thresholds/benchmarks.yaml
uv run python experiments/learned-thresholds/report.py
```

Calibration tensors are written to `runs/qwen3-poles/`.
The fitted thresholds and step-by-step training metrics are in `runs/qwen3-trained/`.
[Report](report.md)

## Stability across batch-order seeds

Compare the short baseline at `0.01` for one epoch with a constant rate of `0.0003` for 30 epochs.
Repeat each setting with batch-order seeds 0, 1, and 2 on the same training windows and initial bands.
The comparison reports the spread and Pearson correlation of per-neuron offsets, and held-out KL, loss, and active share for each seed.
See the [stability report](stability.md) and [30-epoch run config](train_stable.yaml).

Run the calibration and initial baseline above first. The stability study reuses the first run as baseline seed 0.

```bash
for seed in 0 1 2; do
  uv run python scripts/train_bands.py --config experiments/learned-thresholds/train_stable.yaml \
    --seed "$seed" --run-id "qwen3-stable-seed$seed"
done
for seed in 1 2; do
  uv run python scripts/train_bands.py --config experiments/learned-thresholds/train.yaml \
    --seed "$seed" --run-id "qwen3-baseline-seed$seed"
done
uv run python scripts/ablation.py --config experiments/learned-thresholds/stability_eval.yaml
uv run python experiments/learned-thresholds/compare_seeds.py
```
