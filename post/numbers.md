# Numbers of the post

Written by `scripts/post_tables.py`. Do not edit by hand.

## Intro table

WikiText-2 validation. GoodFire's row is quoted from their post.

| Model | Band | Kept | KL | Loss change |
| --- | ---: | ---: | ---: | ---: |
| GoodFire, Qwen3.6-35B-A3B | p5/p95 | 11.2% | 0.162 | +0.091 |
| Qwen3-0.6B | p5/p95 | 11.3% | 1.205 | +1.153 |
| Qwen3-8B | p5/p95 | 13.8% | 0.754 | +0.633 |
| Qwen3-0.6B | learned | 9.8% | 0.303 | +0.242 |
| Qwen3-8B | learned | 12.2% | 0.190 | +0.085 |

Positions: 24,023 for 0.6B, 23,916 for 8B.

## Results: the learned band on both models

|  | Qwen3-8B | Qwen3-0.6B |
| --- | ---: | ---: |
| Values kept, WikiText | 12.2% | 9.8% |
| KL from intact, WikiText | 0.190 | 0.303 |
| KL from intact, held-out Python | 0.133 | 0.291 |

Python positions: 8,028 for 8B, 23,990 for 0.6B. Both are CodeParrot excerpts from one file, but not the same excerpts: 8B read the first 8,000 tokens of an earlier copy, 0.6B reads 24,000 tokens built by `scripts/prepare_text.py`. The 8B training text had Python in it; the 0.6B training text had none.

0.6B snapshot at epoch 12 of 30: kept 11.7%, WikiText KL 0.266.

### Claims under the benchmark figure

- 8B keeps a larger share of the intact model's solved count than 0.6B on every benchmark: True.
- Multiple choice, largest net drop of the learned band: 9% on 8B, 18% on 0.6B.
- GSM8K (strict), net drop in solved count: 10% on 8B, 79% on 0.6B.

## Benchmark counts, Qwen3-8B and Qwen3-0.6B

Problems solved.

|  | Items | 8B intact | 8B p5/p95 | 8B learned | 0.6B intact | 0.6B p5/p95 | 0.6B learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC easy | 1,000 | 824 | 762 | 812 | 647 | 575 | 610 |
| ARC challenge | 1,000 | 522 | 437 | 529 | 328 | 279 | 307 |
| WinoGrande | 1,000 | 732 | 602 | 705 | 601 | 489 | 569 |
| HellaSwag | 1,000 | 580 | 516 | 536 | 398 | 344 | 354 |
| MMLU | 1,000 | 748 | 589 | 683 | 493 | 339 | 404 |
| GSM8K | 256 | 219 | 2 | 197 | 132 | 3 | 28 |
| MATH-500 | 500 | 281 | 43 | 212 | 166 | 5 | 31 |
| MBPP+ | 378 | 256 | 97 | 225 | 161 | 19 | 82 |
| CRUXEval | 800 | 415 | 95 | 348 | 213 | 24 | 149 |
| HumanEval+ | 164 | 96 | 28 | 73 | 38 | 10 | 20 |

## Attention swap, Qwen3-0.6B

Problems solved, every arm from the swap run (eager attention, half batches).

|  | Items | Intact | Learned band | Learned band + intact attention |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 256 | 132 | 25 | 96 |
| MATH-500 | 500 | 166 | 28 | 88 |
| MBPP+ | 378 | 161 | 75 | 108 |
| CRUXEval | 800 | 213 | 153 | 195 |
| HumanEval+ | 164 | 38 | 18 | 25 |

## Comparison with the trained map (Qwen3-0.6B)

|  | Kept, prose | KL, prose | Kept, Python | KL, Python | HumanEval, first 92 problems |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact model | 100% | 0 | 100% | 0 | 45.7 |
| Fixed p5/p95 band | 11.3% | 1.205 | 13.5% | 0.793 | 12.0 |
| Top-300 neurons per token, median fill | 9.8% | 0.635 | 9.8% | 0.535 | 13.0 |
| Top-300, zero fill, trained output map (Shabalin and Piotrowski) | 9.8% | 0.255 | 9.8% | 0.380 | 15.2 |
| Learned band | 9.8% | 0.303 | 10.6% | 0.291 | 21.7 |

### Appendix: full held-out tables

Held-out WikiText-2 validation (24,023 positions):

|  | Values kept | KL divergence | Next-token loss change |
| --- | ---: | ---: | ---: |
| Fixed p5/p95 band | 11.3% | 1.205 | +1.153 |
| Top-300 neurons per token, zero fill | 9.8% | 1.257 | +1.216 |
| Top-300 neurons per token, median fill | 9.8% | 0.635 | +0.590 |
| Top-300, zero fill, trained output map (Shabalin and Piotrowski) | 9.8% | 0.255 | +0.164 |
| Learned band | 9.8% | 0.303 | +0.242 |

Held-out Python (CodeParrot, 23,990 positions):

|  | Values kept | KL divergence | Next-token loss change |
| --- | ---: | ---: | ---: |
| Fixed p5/p95 band | 13.5% | 0.793 | +0.799 |
| Top-300 neurons per token, zero fill | 9.8% | 0.687 | +0.690 |
| Top-300 neurons per token, median fill | 9.8% | 0.535 | +0.535 |
| Top-300, zero fill, trained output map (Shabalin and Piotrowski) | 9.8% | 0.380 | +0.377 |
| Learned band | 10.6% | 0.291 | +0.286 |

## Benchmark counts, learned band and trained map (Qwen3-0.6B)

Problems solved on the same items.

| Benchmark | Items | Intact | Fixed p5/p95 | Learned band | Top-300 + trained map |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC easy | 1,000 | 647 | 575 | 610 | 634 |
| ARC challenge | 1,000 | 328 | 279 | 307 | 291 |
| WinoGrande | 1,000 | 601 | 489 | 569 | 562 |
| HellaSwag | 1,000 | 398 | 344 | 354 | 342 |
| MMLU | 1,000 | 493 | 339 | 404 | 368 |
| GSM8K | 256 | 132 | 3 | 28 | 18 |
| MATH-500 | 500 | 166 | 5 | 31 | 23 |
| MBPP+ | 378 | 161 | 19 | 82 | 52 |
| CRUXEval | 800 | 213 | 24 | 149 | 158 |
| HumanEval+ | 164 | 38 | 10 | 20 | 11 |
| HumanEval, first 92 | 92 | 42 | 11 | 20 | 14 |
