# Gate-specific replacements S at HumanEval/2: necessity (test 1) and add-back (test 2)

S: cells the learned gate replaces while they sit below p5 or above p95. In the intact model S has 182554 cells over 87 tokens (2136 at ' return'). Every model reads the prompt plus the intact completion.

| run | mean KL(intact \|\| run) over the completion | KL at ' return' | log p(intact completion) | top at ' return' | p(' number') |
| --- | ---: | ---: | ---: | --- | ---: |
| intact | 0.0000 | 0.0000 | -3.425 | ' number' | 0.757 |
| learned | 0.0240 | 0.0388 | -3.169 | ' number' | 0.825 |
| learned, S added back | 0.1424 | 0.4774 | -3.934 | ' number' | 0.326 |
| p5/p95 | 0.6120 | 1.1366 | -4.903 | ' ' | 0.163 |
| intact, S ablated | 0.0138 | 0.0176 | -3.369 | ' number' | 0.750 |

## Top 10 at ' return' (logit, probability)

| rank | intact | learned | learned, S added back | p5/p95 | intact, S ablated |
| ---: | --- | --- | --- | --- | --- |
| 1 | ' number' +24.64 (0.757) | ' number' +24.65 (0.825) | ' number' +22.80 (0.326) | ' ' +23.66 (0.383) | ' number' +24.90 (0.750) |
| 2 | ' float' +21.98 (0.053) | ' float' +21.38 (0.031) | ' round' +22.01 (0.148) | ' (' +22.88 (0.175) | ' float' +22.31 (0.056) |
| 3 | ' round' +21.51 (0.033) | ' round' +21.18 (0.026) | ' (' +21.70 (0.108) | ' number' +22.81 (0.163) | ' round' +21.64 (0.029) |
| 4 | ' (' +20.84 (0.017) | ' (' +20.56 (0.014) | ' ' +21.53 (0.092) | ' round' +22.22 (0.090) | ' abs' +21.23 (0.019) |
| 5 | ' abs' +20.62 (0.014) | ' ' +20.22 (0.010) | ' float' +21.14 (0.062) | ' float' +21.85 (0.062) | ' truncate' +21.13 (0.017) |
| 6 | ' ' +20.49 (0.012) | ' truncate' +20.07 (0.008) | ' math' +20.37 (0.029) | ' int' +20.84 (0.023) | ' (' +21.03 (0.016) |
| 7 | ' truncate' +20.25 (0.009) | ' abs' +19.96 (0.008) | ' abs' +20.15 (0.023) | ' abs' +20.24 (0.013) | ' trunc' +20.80 (0.012) |
| 8 | ' trunc' +20.24 (0.009) | ' math' +19.91 (0.007) | ' int' +19.89 (0.018) | ' math' +19.75 (0.008) | ' math' +20.60 (0.010) |
| 9 | ' math' +20.09 (0.008) | ' trunc' +19.75 (0.006) | ' f' +19.68 (0.014) | ' f' +19.62 (0.007) | ' int' +20.52 (0.009) |
| 10 | ' num' +19.87 (0.006) | ' decimal' +19.13 (0.003) | ' num' +19.37 (0.011) | ' -' +19.30 (0.005) | ' ' +20.10 (0.006) |
