# Sweep: learned gates for Qwen3-0.6B-Base, every layer

Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText validation. Training KL: mean over the last epoch.

| run | writers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | WikiText loss change | kept share | minutes |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-mlp-w0.25-seed0` | MLP | p5/p95 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.261 | 0.333 | 0.322 | +0.266 | 0.132 | 55 |
| `qwen3-0.6b-mlp-w0.1-seed0` | MLP | p5/p95 | 0.1 | 0 | 0.003 cosine x15 | 0 | 0.257 | 0.327 | 0.326 | +0.262 | 0.136 | 55 |
| `qwen3-0.6b-mlp-p10p90-w0.25-seed0` | MLP | p10/p90 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.118 | 0.161 | 0.161 | +0.122 | 0.225 | 55 |
| `qwen3-0.6b-mlp-p25p75-w0.25-seed0` | MLP | p25/p75 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.020 | 0.031 | 0.028 | +0.022 | 0.452 | 55 |
