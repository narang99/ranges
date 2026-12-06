# Layer 27 MLP, HumanEval/2 token 82 ' number'

Neurons where the learned and p5/p95 models differ most. All values in percentiles of the neuron's calibration activations. Learned range: the learned gate keeps values below the first number or above the second and replaces the rest with the median (p50).

| neuron | learned range | intact | p5/p95 model | learned model |
| ---: | --- | ---: | ---: | ---: |
| 1940 | < p4.0 or > p96.1 | p3.5 | p99.1 | p1.0 |
| 842 | < p6.9 or > p95.0 | p97.9 | p0.1 | p97.2 |
| 148 | < p5.1 or > p99.6 | p100.0 | p50.0 | p100.0 |
| 334 | < p0.5 or > p96.5 | p0.5 | p50.0 | p0.5 |
| 619 | < p3.2 or > p97.7 | p0.8 | p0.5 | p50.0 |
| 887 | < p6.1 or > p96.5 | p1.2 | p50.0 | p0.5 |
| 2136 | < p2.2 or > p97.8 | p3.5 | p50.0 | p0.5 |
| 2721 | < p4.4 or > p96.4 | p99.0 | p50.0 | p99.5 |
| 2354 | < p3.2 or > p97.8 | p1.3 | p50.0 | p0.7 |
| 1432 | < p3.5 or > p97.2 | p95.4 | p99.2 | p50.0 |
| 1099 | < p3.9 or > p98.1 | p99.4 | p50.0 | p99.2 |
| 643 | < p4.1 or > p99.1 | p73.9 | p99.1 | p50.0 |
| 288 | < p4.3 or > p96.8 | p99.1 | p50.0 | p99.1 |
| 1758 | < p3.9 or > p97.5 | p96.7 | p99.0 | p50.0 |
| 1195 | < p2.9 or > p98.0 | p95.5 | p98.9 | p50.0 |
