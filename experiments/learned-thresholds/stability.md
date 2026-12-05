# Qwen3-8B threshold stability across seeds

Both settings use the same Qwen3 checkpoint, WikiText windows, starting bands, and layers 28–35.
Seeds 0, 1, and 2 change the initial batch order. Each run repeats that order across epochs.

| Adam learning rate | Epochs | Steps per seed | Offset Pearson ↑ | Median offset SD ↓ | Median absolute move | Unstable neurons ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 1 | 81 | 0.396 | 0.0571 | 0.0772 | 28,241 (28.728%) |
| 0.0003 | 30 | 2,430 | 0.965 | 0.0065 | 0.0662 | 1 (0.001%) |

Offsets are measured in units of each neuron's starting p5–p95 width.
Pearson correlation is averaged over seed pairs, layers, and bounds.
Median absolute move is the median magnitude of each threshold's mean offset across the three seeds.
A neuron is unstable if either threshold's sample standard deviation exceeds 0.1 starting widths.

## Held-out WikiText-2

| Adam learning rate | Seed | Active share | KL from intact | Δ next-token loss |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0 | 8.01% | 0.05685 | +0.01340 |
| 0.01 | 1 | 8.01% | 0.05579 | +0.01145 |
| 0.01 | 2 | 7.99% | 0.05747 | +0.01792 |
| 0.0003 | 0 | 7.82% | 0.05834 | +0.02108 |
| 0.0003 | 1 | 7.82% | 0.05848 | +0.02098 |
| 0.0003 | 2 | 7.80% | 0.05841 | +0.02094 |

KL and loss changes are in nats per scored position. Both schedules are constant.
The study varies batch order while holding the training text fixed.

[Per-layer and per-pair statistics](stability.json) · [Held-out evaluation](qwen3-stability-eval/ablation.json)
