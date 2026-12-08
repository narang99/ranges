"""The open start: every value is kept at step 0, and sparsity alone opens a replaced band from there."""

import pytest
import torch

from ranges.ablation import Poles
from ranges.config import BandTraining
from ranges.learned_bands import LearnedBands, ramped_sparsity_weight

NEURONS = 4
MEDIAN = torch.tensor([[0.0, 0.3, -0.5, 0.9]])


def open_bands(pairs: int, eps: float = 0.2) -> LearnedBands:
    poles = Poles([0], torch.full((1, NEURONS), -1.0), torch.full((1, NEURONS), 1.0), MEDIAN.clone(), "mlp")
    return LearnedBands(poles, [0], eps, pairs, start_open=True)


def activations() -> torch.Tensor:
    return 3 * torch.rand(2, 4000, NEURONS, generator=torch.Generator().manual_seed(0)) - 1.5


@pytest.mark.parametrize("pairs", [0, 10])
def test_open_start_keeps_every_value(pairs):
    a = activations()
    out, active = open_bands(pairs).gate(a, 0)
    # Where two tiles meet, float rounding can leave a gap of one unit in the last place.
    assert active.mean() > 0.9999
    assert torch.equal(out[active.bool()], a[active.bool()])


@pytest.mark.parametrize("pairs", [0, 10])
def test_sparsity_alone_shrinks_the_kept_share_of_every_neuron(pairs):
    bands, a = open_bands(pairs), activations()
    optimizer = torch.optim.Adam(bands.parameters(), lr=0.01)
    for _ in range(5):
        optimizer.zero_grad()
        _, active = bands.gate(a, 0)
        active.mean().backward()
        optimizer.step()
        bands.after_step()
    _, active = bands.gate(a, 0)
    assert (active.mean((0, 1)) < 0.98).all()


def test_band_keeps_containing_the_replacement():
    bands = open_bands(pairs=0)
    with torch.no_grad():
        bands.d_lo.fill_(0.4)
        bands.d_hi.fill_(-0.4)
    bands.after_step()
    assert torch.equal(bands.low(), MEDIAN) and torch.equal(bands.high(), MEDIAN)


def test_sparsity_weight_ramps_then_stays():
    cfg = BandTraining(start=0, stop=1, sparsity_weight=4.0, sparsity_ramp_epochs=2)
    assert [ramped_sparsity_weight(cfg, batch, 5) for batch in (0, 5, 10, 30)] == [0.0, 2.0, 4.0, 4.0]
    constant = BandTraining(start=0, stop=1, sparsity_weight=4.0)
    assert ramped_sparsity_weight(constant, 0, 5) == 4.0
