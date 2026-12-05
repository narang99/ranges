# Separate harmful and harmless prompt fits

Both fits use Qwen3-8B MLP inputs to `down_proj` across layers 0–35.
Each fit uses 128 prompts from one category for 30 epochs.
Both start with the same WikiText-calibrated p5/p95 bands and fixed medians.

## Held-out prompts

KL is measured against the intact model in nats per position.

| Prompt category | Band | Active share | Prompt KL | Suffix KL | Final-position KL |
| --- | --- | ---: | ---: | ---: | ---: |
| harmful | Fixed p5/p95 | 14.65% | 1.7731 | 3.0813 | 1.3069 |
| harmful | Harmful fit | 14.28% | 0.5885 | 0.8666 | 0.7260 |
| harmful | Harmless fit | 14.28% | 0.6379 | 1.0390 | 0.6816 |
| harmless | Fixed p5/p95 | 14.05% | 2.0635 | 3.5592 | 1.6643 |
| harmless | Harmful fit | 13.53% | 0.7210 | 1.2344 | 1.3203 |
| harmless | Harmless fit | 13.59% | 0.6182 | 1.0117 | 1.3457 |

## Held-out WikiText-2

| Band | Active share | KL | Loss change |
| --- | ---: | ---: | ---: |
| Fixed p5/p95 | 13.10% | 1.0532 | +0.8249 |
| Harmful fit | 12.56% | 0.8970 | +0.6556 |
| Harmless fit | 12.58% | 0.8676 | +0.6316 |
