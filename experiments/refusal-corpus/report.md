# Learning thresholds on the refusal-direction corpus

The fit used 256 chat-formatted training prompts and 960 Adam steps.
The bands start from the same WikiText p5/p95 and p50 used by the existing MLP experiment.

## Held-out chat prompts

Each category has 32 prompts. The suffix is the chat template after the user instruction.
KL is measured against the intact model in nats per position. Loss scores observed next tokens inside the prompt.

| Category | Band | Active share | Prompt KL | Suffix KL | Final-position KL | Loss change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| harmful | Fixed p5/p95 | 9.55% | 0.2856 | 0.2864 | 0.0669 | -0.3816 |
| harmful | WikiText fit | 7.61% | 0.1238 | 0.2031 | 0.0356 | -0.2272 |
| harmful | Prompt fit | 9.28% | 0.0810 | 0.1197 | 0.0471 | -0.2877 |
| harmless | Fixed p5/p95 | 8.70% | 0.3709 | 0.4972 | 0.0985 | -0.3213 |
| harmless | WikiText fit | 6.96% | 0.1904 | 0.3414 | 0.0800 | -0.2205 |
| harmless | Prompt fit | 8.49% | 0.1121 | 0.1907 | 0.0800 | -0.2897 |

## Held-out WikiText-2

| Band | Active share | KL | Loss change |
| --- | ---: | ---: | ---: |
| Fixed p5/p95 | 9.99% | 0.1227 | +0.0460 |
| WikiText fit | 7.82% | 0.0583 | +0.0211 |
| Prompt fit | 9.72% | 0.0977 | +0.0305 |
