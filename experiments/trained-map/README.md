# Trained map: the comparison arm

Shabalin and Piotrowski (arXiv 2610.24521) keep the top-k MLP neurons per token by |activation| and set the rest to 0.
Then they train a linear map per layer on the MLP output. This folder trains that map on Qwen3-0.6B-Base, as the arm
the learned band is compared with.

- **Selection:** top 300 of 3,072 neurons per token and layer. That keeps 9.8% of the values, the kept share of the
  learned band (`experiments/open-start`).
- **Map:** the MLP output `y` becomes `y W + b`, one `W` (1024 x 1024) and `b` per layer, starting at the identity.
- **Loss:** per-layer FVU against the intact MLP output, plus KL against the intact model, scaled to the FVU's size in
  every batch. Muon on the matrices, Adam on the biases. See `src/ranges/output_map.py` and `src/ranges/map_training.py`.
- **Text:** 3M tokens seen once, 80% WikiText-103 and 20% IMDB. Prose only, like the band gate's training text.
  The step with the lowest KL on 64 held-out windows per corpus is saved.

```
python scripts/train_output_map.py --config experiments/trained-map/train_map.yaml
```

The map is scored by `experiments/open-start/heldout.yaml` and `experiments/open-start/benchmarks.yaml` (arm `trained map`), on
the same text and items as every other arm.

## Training run

RESULT_MAP
