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

One L4, 73 minutes while sharing the GPU with the band training; peak memory 8.3 GB. KL on the 128 held-out windows:

| Step | 0 | 200 | 400 | 600 | 800 | 1000 | 1200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KL | 1.140 | 0.317 | 0.298 | 0.272 | 0.244 | 0.229 | 0.224 |

- The last step is the best, as in the run before the refactor (best KL 0.2240 against 0.2240, both at step 1200).
- Step 0 is the untrained top-300 arm with zero fill.
- The training log is in `runs/qwen3-0.6b-trained-map/training.json`, which is not committed (the map is 118 MB).
