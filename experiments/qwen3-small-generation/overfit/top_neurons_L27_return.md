# Layer 27 MLP, HumanEval/2 token 81 ' return'

Neurons where the learned and p5/p95 models differ most. All values in percentiles of the neuron's calibration activations. Learned range: the learned gate keeps values below the first number or above the second and replaces the rest with the median (p50).

| neuron | learned range | intact | p5/p95 model | learned model |
| ---: | --- | ---: | ---: | ---: |
| 1663 | < p4.1 or > p98.2 | p90.9 | p1.2 | p99.1 |
| 915 | < p1.4 or > p96.5 | p99.5 | p2.5 | p99.4 |
| 680 | < p2.8 or > p96.0 | p99.1 | p50.0 | p0.5 |
| 937 | < p2.3 or > p98.3 | p1.1 | p0.6 | p50.0 |
| 356 | < p3.9 or > p95.1 | p98.0 | p50.0 | p99.1 |
| 994 | < p3.4 or > p94.3 | p97.6 | p50.0 | p99.1 |
| 173 | < p4.2 or > p97.3 | p1.3 | p50.0 | p0.9 |
| 333 | < p7.1 or > p97.8 | p99.8 | p99.1 | p50.0 |
| 783 | < p3.7 or > p97.9 | p95.4 | p98.9 | p50.0 |
| 1312 | < p1.2 or > p97.3 | p99.5 | p50.0 | p1.1 |
| 275 | < p4.6 or > p98.9 | p98.8 | p98.7 | p50.0 |
| 887 | < p6.1 or > p96.5 | p36.2 | p50.0 | p1.3 |
| 218 | < p6.7 or > p94.8 | p96.3 | p98.7 | p50.0 |
| 2928 | < p4.1 or > p98.1 | p96.2 | p98.6 | p50.0 |
| 2259 | < p4.0 or > p98.1 | p98.2 | p98.4 | p50.0 |
