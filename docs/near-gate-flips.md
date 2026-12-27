# How few near-gate neurons does it take to break the model?

Status: KL part done on 2026-12-27. Results: `experiments/qwen3-sentiment-direction/qwen3-8b-mlp-open-w4-seed0/README.md`. Tipping on GSM8K was not run.

## Why

- The gate has hard edges. A value just inside a threshold becomes the median, a value just outside is kept.
- Rounding alone can move a value across an edge. On one short prompt, changing only the batch size moved a gated 0.6B
  logit by up to 2.4 in float32. In float64 the two runs agreed exactly. The intact model moved by 0.00006.
- So a small set of values near their edges may carry much of the damage, or much of the run-to-run noise.

## The idea

- Score every neuron at every prompt token by its distance to the nearest threshold, in that neuron's width (p95 - p5).
- Rank the scores within a prompt. Tip the k closest values over their edge. See how performance changes with k.
- Do the same in the intact model.

## Proposed design (not yet agreed)

- Tip in the gated model: a kept value becomes the median, a replaced value gets its real value back. Report the two
  directions separately, since the second one repairs the model.
- Tip in the intact model: it has no gate, so set the k values closest to a learned threshold to the median.
- k: 0, 1, 10, 100, 1,000 and 10,000 per token, plus a share of all neurons, so 0.6B and 8B can be compared.
- Measure output KL first, because it is cheap. Then run GSM8K at the values of k where KL starts to move.
- Work in float64 for the KL part, or at a fixed batch size, so rounding flips do not mix with the chosen flips.

## Controls

- k random values, tipped the same way.
- k random values with the same change in size (value to median). A tipped value jumps by about its distance to the
  median, so near-edge values are not small changes. Without this control the ranking could only be picking big jumps.
- The k values furthest from any threshold.

## Open choices

- Rank over the whole prompt, or take k per token and layer. The first can pile up in a few layers.
- Tip only while the prompt is read, or at every generated token too.
