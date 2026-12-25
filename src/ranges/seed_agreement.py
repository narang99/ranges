"""Agreement of learned thresholds across seeds.

Input: offsets stacked as [seed, bound, layer, neuron], where bound 0 is lo and 1 is hi, in units of a per-neuron width.
- Spread: the sample SD of each threshold across seeds. A neuron is unstable if either bound's SD exceeds `UNSTABLE`.
- Pearson: per seed pair, layer and bound, the correlation of offsets over neurons; then averaged over seed pairs.
"""

from itertools import combinations

import torch

UNSTABLE = 0.1


def threshold_agreement(stack: torch.Tensor, layers: list[int]) -> dict:
    """Measure spread per threshold and correlation per layer and bound."""
    spread = stack.std(dim=0)
    unstable = spread.amax(dim=0) > UNSTABLE
    centered = stack.double() - stack.double().mean(dim=-1, keepdim=True)
    unit = torch.nn.functional.normalize(centered, dim=-1)
    pairs = {(a, b): (unit[a] * unit[b]).sum(dim=-1) for a, b in combinations(range(len(stack)), 2)}
    correlations = torch.stack(list(pairs.values())).mean(dim=0)
    return {
        "median_offset_std": float(spread.median()),
        "median_absolute_mean_offset": float(stack.mean(dim=0).abs().median()),
        "mean_pairwise_pearson": float(correlations.mean()),
        "pearson_by_seed_pair": {f"{a}-{b}": float(corr.mean()) for (a, b), corr in pairs.items()},
        "unstable_neuron_count": int(unstable.sum()),
        "unstable_neuron_share": float(unstable.float().mean()),
        "layers": [
            {
                "layer": layer,
                "lower_median_offset_std": float(spread[0, row].median()),
                "upper_median_offset_std": float(spread[1, row].median()),
                "lower_pearson": float(correlations[0, row]),
                "upper_pearson": float(correlations[1, row]),
                "unstable_neuron_share": float(unstable[row].float().mean()),
            }
            for row, layer in enumerate(layers)
        ],
    }
