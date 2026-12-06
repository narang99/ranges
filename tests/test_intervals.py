"""Interval bookkeeping on small hand-made inputs."""

import math

import torch

from ranges.intervals import (
    LayerGate,
    disjoint_ranges,
    keep_masks,
    per_neuron_jaccard,
    percentile_from_grid,
    percentile_levels,
    percentile_of,
)
from ranges.poles import quantiles_per_neuron


def test_disjoint_ranges_merge_overlaps_and_drop_tail_extensions():
    pairs = [(0.1, 0.3), (0.25, 0.4), (0.5, 0.6), (0.9, 1.5), (-0.5, 0.02), (0.7, 0.7)]
    # (0.1,0.3)+(0.25,0.4) merge; (0.5,0.6) stays; (0.9,1.5) reaches hi=1.0; (-0.5,0.02) reaches lo=0.0; (0.7,0.7) closed
    assert disjoint_ranges(0.0, 1.0, pairs) == [(0.1, 0.4), (0.5, 0.6)]
    assert disjoint_ranges(0.0, 1.0, [(0.2, 0.3), (0.3, 0.5)]) == [(0.2, 0.5)], "touching pairs merge"
    assert disjoint_ranges(0.0, 1.0, []) == []


def test_keep_masks_split_tail_and_pair_cells():
    acts = torch.tensor([[-2.0], [-0.5], [0.2], [0.5], [2.0]])
    gate = LayerGate(torch.tensor([-1.0]), torch.tensor([1.0]), torch.tensor([[0.1]]), torch.tensor([[0.3]]))
    kept, pair_only = keep_masks(acts, gate)
    assert kept[:, 0].tolist() == [True, False, True, False, True]
    assert pair_only[:, 0].tolist() == [False, False, True, False, False]


def test_jaccard_and_empty_neurons():
    first = torch.tensor([[True, False, False], [True, False, True], [False, False, True]])
    second = torch.tensor([[True, False, True], [False, False, True], [False, False, False]])
    jaccard, both_empty = per_neuron_jaccard(first, second)
    assert jaccard[0] == 0.5 and math.isnan(jaccard[1]) and math.isclose(jaccard[2], 1 / 3, rel_tol=1e-6)
    assert both_empty.tolist() == [False, True, False]


def test_percentile_is_the_share_strictly_below():
    sorted_acts = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    assert percentile_of(sorted_acts, torch.tensor([[1.0, 2.5, -1.0, 9.0]])).tolist() == [[0.25, 0.75, 0.0, 1.0]]


def test_percentile_levels_cover_0_to_100():
    levels = percentile_levels(0.5)
    assert len(levels) == 201 and levels[0] == 0 and levels[-1] == 100 and levels[131] == 65.5


def test_percentile_from_grid_interpolates_and_clamps():
    levels = torch.tensor([0.0, 50.0, 100.0])
    grid = torch.tensor([[0.0, 10.0], [1.0, 20.0], [3.0, 40.0]])  # [level, neuron]
    values = torch.tensor([[0.5, 30.0], [-1.0, 50.0], [1.0, 10.0]])  # [k, neuron]
    expected = torch.tensor([[25.0, 75.0], [0.0, 100.0], [50.0, 0.0]])
    assert torch.allclose(percentile_from_grid(levels, grid, values), expected)


def test_percentile_from_grid_matches_quantiles_of_a_sorted_toy_tensor():
    acts = torch.arange(1001.0)[:, None]  # one neuron with values 0..1000
    levels = percentile_levels(0.5)
    grid = quantiles_per_neuron(acts, (levels / 100).tolist())
    assert abs(float(percentile_from_grid(levels, grid, torch.tensor([[655.0]]))) - 65.5) < 0.15
