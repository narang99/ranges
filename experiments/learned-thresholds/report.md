# Qwen3-8B learned thresholds

Fit 8 MLP layers in 81 Adam steps.
The training loss used 99,355 next-token positions.

## Held-out next-token predictions

WikiText-2 validation, 23,916 scored positions. Loss and KL are in nats per position.

| Model | Active share | Next-token loss | Δ loss | KL from intact |
| --- | ---: | ---: | ---: | ---: |
| Intact | 100% | 2.7485 | 0 | 0 |
| p5/p95 | 9.99% | 2.7946 | +0.0460 | 0.1227 |
| learned | 8.01% | 2.7619 | +0.0134 | 0.0569 |

## Benchmarks

Accuracy is shown for the same seeded sample in each arm. Parentheses show change from intact in percentage points.

| Benchmark | Metric | Items | Intact | p5/p95 | learned |
| --- | --- | ---: | ---: | ---: | ---: |
| mmlu | acc | 500 | 69.4% | 69.8% (+0.4) | 69.8% (+0.4) |
| mmlu | acc_norm | 500 | 69.4% | 69.8% (+0.4) | 69.8% (+0.4) |
| arc_easy | acc | 500 | 81.4% | 81.4% (+0.0) | 81.8% (+0.4) |
| arc_easy | acc_norm | 500 | 81.0% | 81.8% (+0.8) | 81.6% (+0.6) |
| arc_challenge | acc | 500 | 55.4% | 54.4% (-1.0) | 54.2% (-1.2) |
| arc_challenge | acc_norm | 500 | 57.2% | 57.0% (-0.2) | 57.0% (-0.2) |
| hellaswag | acc | 500 | 54.6% | 56.6% (+2.0) | 55.8% (+1.2) |
| hellaswag | acc_norm | 500 | 75.2% | 75.6% (+0.4) | 74.8% (-0.4) |
| winogrande | acc | 500 | 69.4% | 69.4% (+0.0) | 69.6% (+0.2) |
| gsm8k | strict | 128 | 88.3% | 91.4% (+3.1) | 89.8% (+1.6) |
| gsm8k | flexible | 128 | 88.3% | 91.4% (+3.1) | 89.8% (+1.6) |

MMLU, ARC, HellaSwag, and WinoGrande use zero-shot continuation likelihood. GSM8K uses five-shot greedy
generation with up to 256 new tokens. The strict metric requires a `####` answer marker.
The flexible metric scores the last number in the reply. The benchmark JSON includes paired standard errors.

The experiment uses one training seed and changes the last eight MLP layers. Active share covers those layers.

[Training trace](training.json) · [Held-out metrics](qwen3-text-eval/ablation.json) · [Benchmark metrics](qwen3-benchmark-eval/benchmarks.json)
