# Attention swap

Does the learned band lose its written answers because its heads look in the wrong places?

- The intact model and the learned-band model read the same text, as two halves of one batch.
- In every layer, each head of the learned-band model uses the intact model's softmax weights instead of its own.
- Values, MLP outputs and the residual stream stay the learned-band model's own.
- The learned-band model picks each next token, and both read it on the next step.
- This is an upper bound on what better attention could recover: the intact patterns carry the intact model's knowledge.

See `src/ranges/attention_swap.py`. The run also scores the intact model and the plain learned band, with the same eager
attention and batches, as its baselines.

```
python scripts/attention_swap.py --config experiments/attention-swap/attention_swap.yaml
```

The post shows the Qwen3-8B run. Its results were made on branch `qwen3-8b-gates` and are in
`experiments/qwen3-8b/results/attention-swap`. This folder holds the same test on Qwen3-0.6B.

## Qwen3-0.6B

Problems solved, every arm from the swap run (eager attention, half batches).

|  | Items | Intact | Learned band | Learned band + intact attention |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 256 | 132 | 25 | 96 |
| MATH-500 | 500 | 166 | 28 | 88 |
| MBPP+ | 378 | 161 | 75 | 108 |
| CRUXEval | 800 | 213 | 153 | 195 |
| HumanEval+ | 164 | 38 | 18 | 25 |

- Borrowed patterns recover part of every benchmark, most on the maths: GSM8K 25 to 96 of the intact 132, MATH-500
  28 to 88 of 166. HumanEval+ recovers least (18 to 25 of 38).
- The plain learned band here differs from the benchmark run (GSM8K 25 against 28, MBPP+ 75 against 82). This run uses
  eager attention and half the batch size. Compare arms within one run.
- One L4, 6.3 hours, most of it MATH-500.

Results are in `results/attention-swap`.
