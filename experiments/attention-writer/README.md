# Learned thresholds on the Qwen3 attention writer

Learn a lower and upper threshold for each channel entering the attention output projection, `self_attn.o_proj`.
These are the output channels of the attention heads concatenated before they write to the residual stream.
Keep the model weights frozen. Replace values inside their band's thresholds with the corresponding calibration median.

Use Qwen3-8B layers 28–35 and the same WikiText-2 windows, objective, and training budgets as the [MLP experiment](../learned-thresholds/README.md).
Calibrate fresh p5, p50, and p95 values for the attention channels.
Compare constant learning rate 0.01 for one epoch with 0.0003 for 30 epochs across batch-order seeds 0, 1, and 2.
The benchmark comparison uses the 30-epoch seed-0 run, static p5/p95 attention bands, and the intact model.

[Held-out and benchmark report](report.md) · [Three-seed stability report](stability.md)

Run from the repository root with one CUDA GPU.

```bash
exp=experiments/attention-writer
uv sync
uv run python scripts/poles.py --config "$exp/poles.yaml"
for seed in 0 1 2; do
  uv run python scripts/train_bands.py --config "$exp/train.yaml" \
    --seed "$seed" --run-id "qwen3-attn-baseline-seed$seed"
  uv run python scripts/train_bands.py --config "$exp/train_stable.yaml" \
    --seed "$seed" --run-id "qwen3-attn-stable-seed$seed"
done
uv run python scripts/ablation.py --config "$exp/stability_eval.yaml"
uv run python experiments/learned-thresholds/compare_seeds.py --writer attention
uv run python scripts/benchmarks.py --config "$exp/benchmarks.yaml"
cp runs/qwen3-attn-stable-seed0/training.json "$exp/training.json"
uv run python experiments/learned-thresholds/report.py --writer attention
```
