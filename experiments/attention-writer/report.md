# Qwen3-8B attention writer learned thresholds

Fit the attention writer in 8 layers in 2,430 Adam steps.
The training loss used 2,980,650 next-token positions.

## Held-out next-token predictions

WikiText-2 validation, 23,916 scored positions. Loss and KL are in nats per position.

| Model | Active share | Next-token loss | Δ loss | KL from intact |
| --- | ---: | ---: | ---: | ---: |
| Intact | 100% | 2.7485 | 0 | 0 |
| p5/p95 | 11.49% | 2.7425 | -0.0060 | 0.0290 |
| learned | 6.23% | 2.7370 | -0.0115 | 0.0269 |

## Benchmarks

Accuracy is shown for the same seeded sample in each arm. Parentheses show change from intact in percentage points.

| Benchmark | Metric | Items | Intact | p5/p95 | learned |
| --- | --- | ---: | ---: | ---: | ---: |
| mmlu | acc | 500 | 69.4% | 69.2% (-0.2) | 70.4% (+1.0) |
| mmlu | acc_norm | 500 | 69.4% | 69.2% (-0.2) | 70.4% (+1.0) |
| arc_easy | acc | 500 | 81.4% | 81.2% (-0.2) | 82.0% (+0.6) |
| arc_easy | acc_norm | 500 | 81.0% | 81.0% (+0.0) | 80.8% (-0.2) |
| arc_challenge | acc | 500 | 55.4% | 54.8% (-0.6) | 55.2% (-0.2) |
| arc_challenge | acc_norm | 500 | 57.2% | 56.4% (-0.8) | 57.0% (-0.2) |
| hellaswag | acc | 500 | 54.6% | 55.2% (+0.6) | 54.4% (-0.2) |
| hellaswag | acc_norm | 500 | 75.2% | 75.8% (+0.6) | 75.2% (+0.0) |
| winogrande | acc | 500 | 69.4% | 69.0% (-0.4) | 69.0% (-0.4) |
| gsm8k | strict | 128 | 88.3% | 90.6% (+2.3) | 90.6% (+2.3) |
| gsm8k | flexible | 128 | 88.3% | 90.6% (+2.3) | 90.6% (+2.3) |

MMLU, ARC, HellaSwag, and WinoGrande use zero-shot continuation likelihood. GSM8K uses five-shot greedy
generation with up to 256 new tokens. The strict metric requires a `####` answer marker.
The flexible metric scores the last number in the reply. The benchmark JSON includes paired standard errors.

The learned-band figures use batch-order seed 0. Active share covers the last eight layers.

[Training trace](training.json) · [Held-out metrics](qwen3-attn-stability-eval/ablation.json) · [Benchmark metrics](qwen3-attn-benchmark-eval/benchmarks.json)
