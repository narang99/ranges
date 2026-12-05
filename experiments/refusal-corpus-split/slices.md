# Newly retained activation slices

Each slice contains activations retained by the named fit and replaced by the other fit.
The median separates the two tails. Activations were recorded from the intact model.
The table shows the three most frequent slices per side and fit on its own training category.
The rates below use held-out instruction tokens or held-out WikiText tokens.

| Fit | Neuron | Side | Activation slice | Harmful val | Harmless val | WikiText |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| harmful | L32 N4110 | lower | -0.8057 to -0.01009 | 74.34% | 59.37% | 28.59% |
| harmful | L35 N2224 | lower | -0.6743 to -0.03762 | 38.01% | 43.80% | 27.47% |
| harmful | L34 N8089 | lower | -1.363 to -0.7652 | 35.21% | 28.76% | 6.96% |
| harmful | L35 N701 | upper | -0.8802 to -0.206 | 66.48% | 60.42% | 7.88% |
| harmful | L32 N330 | upper | -0.2793 to 0.143 | 65.17% | 70.18% | 32.43% |
| harmful | L33 N10232 | upper | 0.7945 to 1.766 | 61.80% | 60.69% | 33.07% |
| harmless | L27 N2747 | lower | -0.958 to -0.1005 | 73.78% | 81.53% | 18.19% |
| harmless | L30 N1789 | lower | -0.529 to 0.02068 | 63.30% | 72.56% | 27.40% |
| harmless | L35 N5195 | lower | -2.008 to -1.098 | 48.31% | 38.26% | 26.26% |
| harmless | L33 N4150 | upper | -0.4014 to 0.6112 | 79.21% | 75.46% | 37.94% |
| harmless | L35 N7267 | upper | -0.6444 to 0.1611 | 78.84% | 69.66% | 17.10% |
| harmless | L33 N189 | upper | 0.7319 to 1.39 | 35.39% | 35.62% | 19.39% |

[Counts and cutoffs](slices.json) · [Token examples](examples.json)
