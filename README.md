# ranges

Learn per-neuron activation thresholds on a frozen language model and measure how the learned bands affect it.

The [Qwen3-8B experiment](experiments/learned-thresholds/README.md) covers calibration, threshold fitting, held-out loss and KL, and benchmark evaluation.
The [attention writer experiment](experiments/attention-writer/README.md) applies the same method to the channels entering the attention output projection.

## Where learned thresholds fall

These results use the 30-epoch, seed-0 Qwen3-8B fits for layers 28–35.
Each threshold's percentile rank is the fraction of that channel's activations at or below it on the original 24,066 WikiText-2 calibration tokens.
The attention writer has 32,768 channels across the eight layers. The MLP writer has 98,304.

### Upper thresholds

The median upper threshold lands at p97.40 for attention and p96.04 for the MLP.

| Percentile range | Attention `o_proj` | MLP `down_proj` |
| --- | ---: | ---: |
| p50–<p90 | 80 (0.24%) | 445 (0.45%) |
| p90–<p95 | 689 (2.10%) | 11,777 (11.98%) |
| p95–<p97 | 10,336 (31.54%) | 68,696 (69.88%) |
| p97–<p99 | 20,634 (62.97%) | 16,274 (16.55%) |
| p99 and above | 1,029 (3.14%) | 1,112 (1.13%) |

### Lower thresholds

The median lower threshold lands at p2.59 for attention and p3.96 for the MLP.

| Percentile range | Attention `o_proj` | MLP `down_proj` |
| --- | ---: | ---: |
| Below p1 | 1,001 (3.05%) | 1,163 (1.18%) |
| p1–<p3 | 20,681 (63.11%) | 16,215 (16.49%) |
| p3–<p5 | 10,290 (31.40%) | 69,058 (70.25%) |
| p5–<p10 | 713 (2.18%) | 11,403 (11.60%) |
| p10–<p50 | 83 (0.25%) | 465 (0.47%) |

### Middle percentile ranges

Counts are shown for the thresholds in p10–<p50 on the lower side and p50–<p90 on the upper side.

| Lower percentile range | Attention | MLP | Upper percentile range | Attention | MLP |
| --- | ---: | ---: | --- | ---: | ---: |
| p40–<p50 | 0 | 5 | p50–<p60 | 0 | 5 |
| p35–<p40 | 0 | 9 | p60–<p65 | 0 | 11 |
| p30–<p35 | 1 | 18 | p65–<p70 | 1 | 22 |
| p25–<p30 | 4 | 35 | p70–<p75 | 3 | 32 |
| p20–<p25 | 9 | 57 | p75–<p80 | 14 | 59 |
| p15–<p20 | 24 | 84 | p80–<p85 | 24 | 82 |
| p10–<p15 | 45 | 257 | p85–<p90 | 38 | 234 |
| **Total** | **83** | **465** | **Total** | **80** | **445** |
