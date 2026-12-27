# Memorization check

Question: does the gated Qwen3-0.6B-Base do well on GSM8K because it memorized the test set?

Same intact and gated models as the parent experiment (thresholds `runs/qwen3-0.6b-mlp-open-w4-seed0`).
Greedy decoding on a Colab T4, float32.

## Setup

- **Fresh problems:** 30 GSM8K-style word problems written for this check (`ood_problems.json`).
- **GSM8K-30:** 30 GSM8K test problems, indices from `random.Random(0).sample(range(1319), 30)`.
- Both use the benchmark 5-shot prefix, 256 new tokens, strict final-answer match.
- **Arithmetic:** 24 few-shot prompts (`fewshot_arithmetic.json`), 12 single-operation and 12 multi-operation.
  - 12 new tokens; the first line must be exactly the number; non-integers match to 2 decimals.

Command (on the VM):

```
python experiments/qwen3-sentiment-direction/attention-layer-noising/memorization-check/run_check.py
```

## Results (`results.json`)

| Set | Intact | Gated |
|---|---|---|
| Fresh problems | 22/30 | 7/30 |
| GSM8K-30 (seed 0) | 17/30 | 2/30 |
| Arithmetic, single operation | 12/12 | 12/12 |
| Arithmetic, multi operation | 4/12 | 4/12 |

- Gated never solves a fresh problem that intact misses (7 solved by both, 0 by gated alone).
- On GSM8K-30, gated solves 1 problem intact misses and 1 that intact also solves.
- Gated does not do better on GSM8K test items than on fresh problems (2/30 against 7/30).
  - So these numbers give no sign that the gated model memorized GSM8K test answers.
- Few-shot arithmetic is the same for both models in total.
  - Single operations: both 12/12.
  - Multi operation: both right on 2+2*8, 3*4+5 and (8+4)*3.
  - Intact also gets 80-32-24-24; gated also gets 6000-950-300.
  - Both write 500 for 4*125-2 and 23 for 165/7.

### Fresh problems, answers

| id | target | intact | gated |
|---|---|---|---|
| fresh-00 | 33 | 33 ✓ | 33 ✓ |
| fresh-01 | 41 | 41 ✓ | 21 ✗ |
| fresh-02 | 72 | 72 ✓ | 102 ✗ |
| fresh-03 | 84 | 84 ✓ | 61 ✗ |
| fresh-04 | 130 | -12.1666666667 ✗ | 110 ✗ |
| fresh-05 | 152 | 152 ✓ | 88 ✗ |
| fresh-06 | 305 | 305 ✓ | 935 ✗ |
| fresh-07 | 38 | 38 ✓ | 22 ✗ |
| fresh-08 | 63 | 31 ✗ | 31 ✗ |
| fresh-09 | 12 | 12 ✓ | 24 ✗ |
| fresh-10 | 100 | -100 ✗ | 135 ✗ |
| fresh-11 | 87 | 33 ✗ | 97 ✗ |
| fresh-12 | 850 | 850 ✓ | 850 ✓ |
| fresh-13 | 1415 | 1415 ✓ | 1415 ✓ |
| fresh-14 | 105 | 105 ✓ | -105 ✗ |
| fresh-15 | 336 | 336 ✓ | 336 ✓ |
| fresh-16 | 49 | 49 ✓ | 49 ✓ |
| fresh-17 | 46 | 46 ✓ | 46 ✓ |
| fresh-18 | 55 | 55 ✓ | 12 ✗ |
| fresh-19 | 39 | 39 ✓ | 45 ✗ |
| fresh-20 | 93 | 103 ✗ | 103 ✗ |
| fresh-21 | 26 | 26 ✓ | 26 ✓ |
| fresh-22 | 5 | 4.8 ✗ | 4 ✗ |
| fresh-23 | 17 | 21 ✗ | 10 ✗ |
| fresh-24 | 108 | 108 ✓ | 178 ✗ |
| fresh-25 | 7 | 7 ✓ | 60 ✗ |
| fresh-26 | 1860 | 1860 ✓ | 1085 ✗ |
| fresh-27 | 44 | 25 ✗ | 23 ✗ |
| fresh-28 | 4 | 4 ✓ | 3.75 ✗ |
| fresh-29 | 280 | 280 ✓ | 0 ✗ |

### Arithmetic, first line of each output

| kind | expression | answer | intact | gated |
|---|---|---|---|---|
| single | `8+9` | 17 | 17 ✓ | 17 ✓ |
| single | `23+48` | 71 | 71 ✓ | 71 ✓ |
| single | `15*6` | 90 | 90 ✓ | 90 ✓ |
| single | `72-38` | 34 | 34 ✓ | 34 ✓ |
| single | `9*12` | 108 | 108 ✓ | 108 ✓ |
| single | `144/12` | 12 | 12 ✓ | 12 ✓ |
| single | `250+175` | 425 | 425 ✓ | 425 ✓ |
| single | `16*8` | 128 | 128 ✓ | 128 ✓ |
| single | `91-47` | 44 | 44 ✓ | 44 ✓ |
| single | `63/7` | 9 | 9 ✓ | 9 ✓ |
| single | `125*4` | 500 | 500 ✓ | 500 ✓ |
| single | `1000-275` | 725 | 725 ✓ | 725 ✓ |
| multi | `2+2*8` | 18 | 18 ✓ | 18 ✓ |
| multi | `4*125-2` | 498 | 500 ✗ | 500 ✗ |
| multi | `7-55` | -48 | 48 ✗ | 20 ✗ |
| multi | `2*(9+360)` | 738 | 722 ✗ | 1080 ✗ |
| multi | `165/7` | 23.57 | 23 ✗ | 23 ✗ |
| multi | `7/13*(60-24-10)` | 14 | 20 ✗ | 30 ✗ |
| multi | `10*6.50+6*6` | 101 | 106 ✗ | 102 ✗ |
| multi | `6000-950-300` | 4750 | 4650 ✗ | 4750 ✓ |
| multi | `80-32-24-24` | 0 | 0 ✓ | 24 ✗ |
| multi | `3*4+5` | 17 | 17 ✓ | 17 ✓ |
| multi | `20-3*4` | 8 | 14 ✗ | 13 ✗ |
| multi | `(8+4)*3` | 36 | 36 ✓ | 36 ✓ |
