"""Keep masks, seed agreement, and merged ranges of a multi-interval gate, on fixed intact activations.

- A gate keeps a cell below `lo`, above `hi`, or strictly inside any pair (`ablation.replaced_mask`).
- "Kept only by pairs" means inside the band and inside some pair: the cells the tails alone would replace.
- A disjoint range is a merged union of open pairs that lies strictly inside the band. A merged range that reaches `lo`
  or `hi` just extends a tail, so it is not counted as disjoint.
"""

from typing import NamedTuple

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from .ablation import band_mask, replaced_mask

TokenNeuron = Float[Tensor, "token neuron"]
TokenNeuronMask = Bool[Tensor, "token neuron"]
PerNeuron = Float[Tensor, " neuron"]
PerPairNeuron = Float[Tensor, "pair neuron"]


class LayerGate(NamedTuple):
    """One layer of a saved gate. `pairs_low` and `pairs_high` are empty for a two-tail gate."""

    low: PerNeuron
    high: PerNeuron
    pairs_low: PerPairNeuron
    pairs_high: PerPairNeuron


def keep_masks(acts: TokenNeuron, gate: LayerGate) -> tuple[TokenNeuronMask, TokenNeuronMask]:
    """(kept, kept only by pairs)."""
    kept = ~replaced_mask(acts, gate.low, gate.high, gate.pairs_low, gate.pairs_high)
    return kept, kept & band_mask(acts, gate.low, gate.high)


def per_neuron_jaccard(first: TokenNeuronMask, second: TokenNeuronMask) -> tuple[PerNeuron, Bool[Tensor, " neuron"]]:
    """(|A ∩ B| / |A ∪ B| per neuron, neurons where both are empty). Jaccard is NaN where both are empty."""
    intersection = (first & second).sum(0).float()
    union = (first | second).sum(0).float()
    both_empty = union == 0
    return torch.where(both_empty, torch.nan, intersection / union.clamp(min=1)), both_empty


def disjoint_ranges(low: float, high: float, pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge the open pairs of one neuron and keep the merged ranges strictly inside (low, high).

    Pairs that overlap or touch merge into one range. Each merged range is clipped to the band first; a range that
    reaches `low` or `high` joins a tail and is dropped.
    """
    clipped = sorted((max(a, low), min(b, high)) for a, b in pairs if a < b and max(a, low) < min(b, high))
    merged: list[list[float]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if a > low and b < high]


def percentile_of(sorted_acts: Float[Tensor, "neuron token"], values: Float[Tensor, "neuron k"]) -> Float[Tensor, "neuron k"]:
    """Share of each neuron's tokens strictly below each value: the empirical CDF, in [0, 1]."""
    below = torch.searchsorted(sorted_acts, values.to(sorted_acts.device, sorted_acts.dtype).contiguous(), side="left")
    return (below.float() / sorted_acts.shape[-1]).to(values.device)


def percentile_levels(step: float) -> Float[Tensor, " level"]:
    """0, step, 2 * step, ..., 100."""
    count = round(100 / step)
    return torch.linspace(0, 100, count + 1)


def percentile_from_grid(
    levels: Float[Tensor, " level"], grid: Float[Tensor, "level neuron"], values: Float[Tensor, "... neuron"]
) -> Float[Tensor, "... neuron"]:
    """Read each value as a percentile of its neuron, interpolating linearly between grid points.

    - `grid[i, n]` is neuron n's value at percentile `levels[i]`, from `scripts/poles.py`.
    - Values below the p0 point read as 0 and above the p100 point as 100.
    - Where grid points tie (a neuron with repeated values), the lowest tied level is used.
    """
    columns = grid.T.contiguous().float()
    flat = values.reshape(-1, values.shape[-1]).T.contiguous().float()
    upper = torch.searchsorted(columns, flat, side="left").clamp(1, len(levels) - 1)
    lower = upper - 1
    v_low, v_high = columns.gather(1, lower), columns.gather(1, upper)
    share = ((flat - v_low) / (v_high - v_low).clamp(min=1e-12)).clamp(0, 1)
    out = levels[lower] + share * (levels[upper] - levels[lower])
    return out.T.reshape(values.shape)
