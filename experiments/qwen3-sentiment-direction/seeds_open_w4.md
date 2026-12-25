# Sweep: learned gates for Qwen3-0.6B-Base

Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText validation. Training KL: mean over the last epoch.

| run | writers | layers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | WikiText loss change | kept share | minutes |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-mlp-open-w4-seed1` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 1 | 0.217 | 0.301 | 0.308 | +0.245 | 0.098 | 46 |
| `qwen3-0.6b-mlp-open-w4-seed2` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 2 | 0.217 | 0.302 | 0.309 | +0.244 | 0.098 | 46 |
| `qwen3-0.6b-mlp-open-w4-seed3` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 3 | 0.217 | 0.300 | 0.305 | +0.243 | 0.098 | 46 |
