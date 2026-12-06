# What supplies S's push in the learned model (HumanEval/2 completion tokens)

S has 10763 cells at these 5 tokens. s = the push S gave in the intact model that the learned model lost (minus the S cells' change), read as logits. Coefficient: how much of s a group supplies (+1 restores it fully). Inner products in the KL metric of the intact distribution. Pieces add up to the change of the final residual (max gap 1.4e-04).

| token | <s,s>/2 (KL S alone would cost) | other replaced | pushed into band | pushed out of band | kept drift | attention | all others | KL-size of learned minus intact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ' return' -> ' number' | 0.0114 | +2.11 | -0.42 | +0.63 | -7.44 | +4.20 | -0.91 | 0.0713 |
| ' number' -> ' -' | 0.0054 | -0.68 | +0.57 | -0.23 | +0.56 | +1.17 | +1.39 | 0.0104 |
| ' -' -> ' int' | 0.0152 | +0.43 | +0.59 | -0.47 | +1.81 | -1.62 | +0.74 | 0.0352 |
| ' int' -> '(number' | 0.0002 | -1.93 | -1.18 | +0.68 | +7.24 | -5.12 | -0.31 | 0.0069 |
| '(number' -> ')\n\n' | 0.0061 | +2.64 | +2.27 | +1.02 | -1.39 | -3.26 | +1.27 | 0.0126 |

Cosine with s (direction only, same metric):

| token | other replaced | pushed into band | pushed out of band | kept drift | attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| ' return' | +0.80 | -0.48 | +0.79 | -0.92 | +0.84 |
| ' number' | -0.45 | +0.70 | -0.51 | +0.42 | +0.81 |
| ' -' | +0.29 | +0.41 | -0.59 | +0.41 | -0.42 |
| ' int' | -0.36 | -0.35 | +0.54 | +0.29 | -0.31 |
| '(number' | +0.90 | +0.88 | +0.94 | -0.64 | -0.77 |
