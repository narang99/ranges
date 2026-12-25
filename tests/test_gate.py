"""The gate's forward pass is the hard band ablation. Its threshold gradients match the closed form, cell by cell."""

import pytest
import torch

from ranges.ablation import inside_band
from ranges.gate import BandGate, LearnedBands
from ranges.thresholds import Bands

BATCH, SEQ, NEURONS = 2, 7, 5


@pytest.fixture
def gate_inputs():
    values = torch.randn(BATCH, SEQ, NEURONS, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    low = torch.tensor([-0.5, -1.0, 0.2, -0.3, 0.4], requires_grad=True)
    high = torch.tensor([0.5, 1.0, 0.9, -0.4, 1.2], requires_grad=True)  # neuron 3 has low > high: always kept
    median = torch.tensor([0.0, 0.1, 0.5, -0.35, 0.8])
    kernel_width = torch.tensor([0.4, 0.6, 0.3, 0.2, 0.5])
    return values, low, high, median, kernel_width


def test_forward_is_the_hard_band_ablation(gate_inputs):
    values, low, high, median, _ = gate_inputs
    out, kept = BandGate.apply(*gate_inputs)
    replaced = inside_band(values, low, high)
    assert torch.equal(out, torch.where(replaced, median.to(values.dtype), values))
    assert torch.equal(kept, (~replaced).float())
    assert kept[..., 3].all()


def closed_form_threshold_grads(values, low, high, median, kernel_width, grad_out, grad_kept):
    """d loss / d low and d loss / d high per neuron, one cell at a time."""
    grad_low, grad_high = torch.zeros(NEURONS), torch.zeros(NEURONS)
    for b in range(BATCH):
        for s in range(SEQ):
            for n in range(NEURONS):
                value, lo, hi, width = (float(x) for x in (values[b, s, n], low[n], high[n], kernel_width[n]))
                grad_gate = float(grad_out[b, s, n]) * (value - float(median[n])) + float(grad_kept[b, s, n])
                if abs(value - lo) < width / 2 and value < hi:
                    grad_low[n] += grad_gate / width
                if abs(value - hi) < width / 2 and value > lo:
                    grad_high[n] -= grad_gate / width
    return grad_low, grad_high


def test_threshold_gradients_match_the_closed_form(gate_inputs):
    values, low, high, median, kernel_width = gate_inputs
    out, kept = BandGate.apply(*gate_inputs)
    grad_out = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    grad_kept = torch.randn(BATCH, SEQ, NEURONS)
    torch.autograd.backward([out, kept], [grad_out, grad_kept])
    expected_low, expected_high = closed_form_threshold_grads(
        values, low.detach(), high.detach(), median, kernel_width, grad_out, grad_kept
    )
    assert expected_low.count_nonzero() and expected_high.count_nonzero(), "no cell fell inside a kernel"
    assert torch.allclose(low.grad, expected_low, atol=1e-5)
    assert torch.allclose(high.grad, expected_high, atol=1e-5)


def test_value_gradient_passes_only_where_the_value_stays(gate_inputs):
    values, low, high, _, _ = gate_inputs
    values.requires_grad_(True)
    out, _ = BandGate.apply(*gate_inputs)
    out.float().sum().backward()
    assert torch.equal(values.grad, (~inside_band(values, low, high)).to(values.dtype))


MEDIAN = torch.tensor([[0.0, 0.3, -0.5, 0.9]])


@pytest.fixture
def open_bands() -> LearnedBands:
    return LearnedBands(Bands([0], torch.full((1, 4), -1.0), torch.full((1, 4), 1.0), MEDIAN))


def gated(bands: LearnedBands, values: torch.Tensor, kernel_width: float = 0.2):
    return BandGate.apply(values, bands.low()[0], bands.high()[0], bands.median[0], kernel_width * bands.width[0])


def test_open_start_keeps_every_value(open_bands):
    values = 3 * torch.rand(2, 4000, 4) - 1.5
    out, kept = gated(open_bands, values)
    assert kept.all() and torch.equal(out, values)


def test_sparsity_alone_opens_a_replaced_band_in_every_neuron(open_bands):
    values = 3 * torch.rand(2, 4000, 4, generator=torch.Generator().manual_seed(0)) - 1.5
    optimizer = torch.optim.Adam(open_bands.parameters(), lr=0.01)
    for _ in range(5):
        optimizer.zero_grad()
        gated(open_bands, values)[1].mean().backward()
        optimizer.step()
        open_bands.keep_median_inside()
    assert (gated(open_bands, values)[1].mean((0, 1)) < 0.98).all()


def test_the_band_keeps_containing_the_median(open_bands):
    with torch.no_grad():
        open_bands.low_offset.fill_(0.4)
        open_bands.high_offset.fill_(-0.4)
    open_bands.keep_median_inside()
    assert torch.equal(open_bands.low(), MEDIAN) and torch.equal(open_bands.high(), MEDIAN)
    assert open_bands.summary()[0].fully_kept_neurons == 4
