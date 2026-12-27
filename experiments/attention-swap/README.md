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

RESULT_SWAP
