# Sweep: learned gates for Qwen3-0.6B-Base

Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText validation. Training KL: mean over the last epoch.

| run | writers | layers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | WikiText loss change | kept share | minutes |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-mlp-open-w4-const-seed1` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 1 | 0.279 | 0.362 | 0.380 | +0.302 | 0.080 | 46 |
| `qwen3-0.6b-mlp-open-w4-const-seed2` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 2 | 0.278 | 0.367 | 0.385 | +0.307 | 0.080 | 46 |
| `qwen3-0.6b-mlp-open-w4-const-seed3` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 3 | 0.278 | 0.362 | 0.384 | +0.299 | 0.080 | 46 |
