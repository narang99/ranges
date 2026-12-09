# Sweep: learned gates for Qwen3-0.6B-Base

Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText validation. Training KL: mean over the last epoch.

Runs before the `open-w4-seed1` to `seed3` rows ran on Colab T4s and L4s. Those three and the `const` rows ran on one H200, with the
poles rebuilt locally (`scripts/poles.py`), so their minutes are not comparable.

| run | writers | layers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | WikiText loss change | kept share | minutes |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-mlp-p15p85-w0.25-seed0` | MLP | 0-27 | p15/p85 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.064 | 0.092 | 0.088 | +0.063 | 0.308 | 55 |
| `qwen3-0.6b-joint-p10p90-w0.25-seed0` | MLP + attention | 0-27 | p10/p90 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.331 | 0.404 | 0.407 | +0.322 | 0.216 | 59 |
| `qwen3-0.6b-mlp-w0.25-seed0` | MLP | 0-27 | p5/p95 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.261 | 0.333 | 0.322 | +0.266 | 0.132 | 55 |
| `qwen3-0.6b-mlp-w0.1-seed0` | MLP | 0-27 | p5/p95 | 0.1 | 0 | 0.003 cosine x15 | 0 | 0.257 | 0.327 | 0.326 | +0.262 | 0.136 | 55 |
| `qwen3-0.6b-mlp-p10p90-w0.25-seed0` | MLP | 0-27 | p10/p90 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.118 | 0.161 | 0.161 | +0.122 | 0.225 | 55 |
| `qwen3-0.6b-mlp-p10p90-w0.25-seed1` | MLP | 0-27 | p10/p90 | 0.25 | 0 | 0.003 cosine x15 | 1 | 0.118 | 0.163 | 0.157 | +0.128 | 0.225 | 54 |
| `qwen3-0.6b-mlp-p10p90-w0.25-lr0.01-seed0` | MLP | 0-27 | p10/p90 | 0.25 | 0 | 0.01 cosine x15 | 0 | 0.075 | 0.127 | 0.123 | +0.087 | 0.251 | 55 |
| `qwen3-0.6b-mlp-p25p75-w0.25-seed0` | MLP | 0-27 | p25/p75 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.020 | 0.031 | 0.028 | +0.022 | 0.452 | 55 |
| `qwen3-0.6b-mlp-w0.25-pairs10-seed0` | MLP | 0-27 | p5/p95 | 0.25 | 10 | 0.003 cosine x15 | 0 | 0.046 | 0.081 | 0.078 | +0.047 | 0.326 | 76 |
| `qwen3-0.6b-mlp-p10p90-w0.25-pairs10-seed0` | MLP | 0-27 | p10/p90 | 0.25 | 10 | 0.003 cosine x15 | 0 | 0.034 | 0.056 | 0.054 | +0.030 | 0.362 | 77 |
| `qwen3-0.6b-mlp-p10p90-w0.25-fp16-seed0` | MLP | 0-27 | p10/p90 | 0.25 | 0 | 0.003 cosine x15 | 0 | 0.126 | 0.170 | 0.167 | +0.131 | 0.223 | 10 |
| `qwen3-0.6b-mlp-p20p80-w4-wide-seed0` | MLP | 0-27 | p20/p80 | 4.0 | 0 | 0.01 cosine x15 | 0 | 0.176 | 0.232 | 0.231 | +0.184 | 0.137 | 56 |
| `qwen3-0.6b-mlp-open-w4-seed0` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 0 | 0.218 | 0.305 | 0.305 | +0.243 | 0.098 | 111 |
| `qwen3-0.6b-mlp-open-w4-pairs10-seed0` | MLP | 0-27 | open (all kept) | 4.0 | 10 | 0.005 cosine x30 | 0 | 0.186 | 0.266 | 0.269 | +0.212 | 0.112 | 154 |
| `qwen3-0.6b-mlp-open-w4-seed1` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 1 | 0.217 | 0.301 | 0.308 | +0.245 | 0.098 | 46 |
| `qwen3-0.6b-mlp-open-w4-seed2` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 2 | 0.217 | 0.302 | 0.309 | +0.244 | 0.098 | 46 |
| `qwen3-0.6b-mlp-open-w4-seed3` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 cosine x30 | 3 | 0.217 | 0.300 | 0.305 | +0.243 | 0.098 | 46 |
| `qwen3-0.6b-mlp-open-w4-const-seed1` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 1 | 0.279 | 0.362 | 0.380 | +0.302 | 0.080 | 46 |
| `qwen3-0.6b-mlp-open-w4-const-seed2` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 2 | 0.278 | 0.367 | 0.385 | +0.307 | 0.080 | 46 |
| `qwen3-0.6b-mlp-open-w4-const-seed3` | MLP | 0-27 | open (all kept) | 4.0 | 0 | 0.005 constant x30 | 3 | 0.278 | 0.362 | 0.384 | +0.299 | 0.080 | 46 |

## Fixed start bands (no learning)

| run | writers | layers | band | WikiText KL | IMDB KL | WikiText loss change | kept share |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-mlp-fixed-p5p95` | MLP | 0-27 | p5/p95 | 1.206 | 0.977 | +1.155 | 0.113 |
| `qwen3-0.6b-mlp-fixed-p10p90` | MLP | 0-27 | p10/p90 | 0.381 | 0.365 | +0.351 | 0.215 |
| `qwen3-0.6b-mlp-fixed-p25p75` | MLP | 0-27 | p25/p75 | 0.042 | 0.038 | +0.034 | 0.507 |
| `qwen3-0.6b-joint-fixed-p10p90` | MLP + attention | 0-27 | p10/p90 | 1.311 | 1.173 | +1.243 | 0.209 |
| `qwen3-0.6b-mlp-fixed-p15p85` | MLP | 0-27 | p15/p85 | 0.178 | 0.170 | +0.157 | 0.313 |
| `qwen3-0.6b-mlp-fixed-p20p80` | MLP | 0-27 | p20/p80 | 0.088 | 0.082 | +0.076 | 0.410 |
| `qwen3-0.6b-mlp-fixed-random` | MLP | 0-27 | random: lo from p5-p20, hi from p80-p95 | 0.360 | 0.337 | +0.336 | 0.263 |
| `qwen3-0.6b-mlp-from4-fixed-p5p95` | MLP | 4-27 | p5/p95 | 0.809 | 0.679 | +0.756 | 0.113 |
| `qwen3-0.6b-mlp-from4-fixed-p10p90` | MLP | 4-27 | p10/p90 | 0.291 | 0.282 | +0.252 | 0.214 |
| `qwen3-0.6b-mlp-from4-fixed-p15p85` | MLP | 4-27 | p15/p85 | 0.139 | 0.135 | +0.114 | 0.312 |
| `qwen3-0.6b-mlp-from4-fixed-p20p80` | MLP | 4-27 | p20/p80 | 0.068 | 0.066 | +0.051 | 0.409 |
