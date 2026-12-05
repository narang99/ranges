# Qwen3-8B attention writer threshold stability across seeds

Both settings use the same Qwen3 checkpoint, WikiText windows, starting bands, and layers 28–35.
Seeds 0, 1, and 2 change the initial batch order. Each run repeats that order across epochs.

| Adam learning rate | Epochs | Steps per seed | Offset Pearson ↑ | Median offset SD ↓ | Median absolute move | Unstable channels ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 1 | 81 | 0.761 | 0.0504 | 0.2963 | 6,951 (21.213%) |
| 0.0003 | 30 | 2,430 | 0.990 | 0.0070 | 0.2435 | 2 (0.006%) |

Offsets are measured in units of each channel's starting p5–p95 width.
Pearson correlation is averaged over seed pairs, layers, and bounds.
Median absolute move is the median magnitude of each threshold's mean offset across the three seeds.
A writer channel is unstable if either threshold's sample standard deviation exceeds 0.1 starting widths.

## Held-out WikiText-2

| Adam learning rate | Seed | Active share | KL from intact | Δ next-token loss |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0 | 5.66% | 0.02851 | -0.01242 |
| 0.01 | 1 | 5.67% | 0.02806 | -0.01113 |
| 0.01 | 2 | 5.65% | 0.02827 | -0.01178 |
| 0.0003 | 0 | 6.23% | 0.02693 | -0.01150 |
| 0.0003 | 1 | 6.22% | 0.02708 | -0.01118 |
| 0.0003 | 2 | 6.21% | 0.02712 | -0.01169 |

KL and loss changes are in nats per scored position. Both schedules are constant.
The study varies batch order while holding the training text fixed.

[Per-layer and per-pair statistics](stability.json) · [Held-out evaluation](qwen3-attn-stability-eval/ablation.json)
