"""`BandGate`: the forward pass is the hard band ablation, and the threshold gradients are the rectangle-kernel closed
form of `learned_bands` (JumpReLU straight-through), checked against plain loops."""

import torch

from ranges.ablation import band_mask
from ranges.learned_bands import BandGate, MultiBandGate, pair_start_centers

torch.manual_seed(0)
BATCH, SEQ, NEURONS = 2, 7, 5


def gate_inputs():
    a = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    low = torch.tensor([-0.5, -1.0, 0.2, -0.3, 0.4], requires_grad=True)
    high = torch.tensor([0.5, 1.0, 0.9, -0.4, 1.2], requires_grad=True)  # neuron 3 has low > high: never ablated
    replacement = torch.tensor([0.0, 0.1, 0.5, -0.35, 0.8])
    kernel_width = torch.tensor([0.4, 0.6, 0.3, 0.2, 0.5])
    return a, low, high, replacement, kernel_width


def test_forward_is_the_hard_band_ablation():
    a, low, high, replacement, kernel_width = gate_inputs()
    out, active = BandGate.apply(a, low, high, replacement, kernel_width)
    in_band = band_mask(a, low, high)
    assert torch.equal(out, torch.where(in_band, replacement.to(a.dtype), a))
    assert torch.equal(active, (~in_band).float())
    assert not in_band[..., 3].any()


def closed_form_threshold_grads(a, low, high, replacement, kernel_width, grad_out, grad_active):
    """dL/dlo and dL/dhi per neuron, one cell at a time."""
    grad_low, grad_high = torch.zeros(NEURONS), torch.zeros(NEURONS)
    for b in range(BATCH):
        for s in range(SEQ):
            for n in range(NEURONS):
                v, lo, hi, e = float(a[b, s, n]), float(low[n].detach()), float(high[n].detach()), float(kernel_width[n])
                dl_da_gate = float(grad_out[b, s, n]) * (v - float(replacement[n])) + float(grad_active[b, s, n])
                if abs(v - lo) < e / 2 and v < hi:
                    grad_low[n] += dl_da_gate / e
                if abs(v - hi) < e / 2 and v > lo:
                    grad_high[n] -= dl_da_gate / e
    return grad_low, grad_high


def test_threshold_gradients_match_the_closed_form():
    a, low, high, replacement, kernel_width = gate_inputs()
    out, active = BandGate.apply(a, low, high, replacement, kernel_width)
    grad_out = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    grad_active = torch.randn(BATCH, SEQ, NEURONS)
    torch.autograd.backward([out, active], [grad_out, grad_active])
    expected_low, expected_high = closed_form_threshold_grads(a, low, high, replacement, kernel_width, grad_out, grad_active)
    assert expected_low.count_nonzero() > 0 and expected_high.count_nonzero() > 0, "no cell fell inside a kernel"
    assert torch.allclose(low.grad, expected_low, atol=1e-5)
    assert torch.allclose(high.grad, expected_high, atol=1e-5)


def test_value_gradient_passes_only_where_the_value_stays():
    a, low, high, replacement, kernel_width = gate_inputs()
    a.requires_grad_(True)
    out, _ = BandGate.apply(a, low, high, replacement, kernel_width)
    out.float().sum().backward()
    assert torch.equal(a.grad, (~band_mask(a, low, high)).to(a.dtype))


# Bounded pairs: `MultiBandGate`.

PAIRS = 3


def multi_gate_inputs():
    a, low, high, replacement, kernel_width = gate_inputs()
    pairs_low = torch.tensor(
        [[-0.4, -0.2, 0.3, -1.0, 0.5], [-0.3, 0.0, 0.6, -1.0, 0.7], [0.1, 0.3, 0.6, -1.0, 0.9]], requires_grad=True
    )
    pairs_high = torch.tensor(
        [[0.0, 0.2, 0.5, 1.0, 0.6], [0.1, 0.4, 0.8, 1.0, 0.7], [0.4, 0.7, 0.6, 1.0, 1.0]], requires_grad=True
    )  # pairs 0 and 1 overlap; pair 1 of neuron 4 and pair 2 of neuron 2 are closed (low == high)
    return a, low, high, pairs_low, pairs_high, replacement, kernel_width


def test_multi_gate_forward_keeps_the_union_once():
    a, low, high, pairs_low, pairs_high, replacement, kernel_width = multi_gate_inputs()
    out, active = MultiBandGate.apply(a, low, high, pairs_low, pairs_high, replacement, kernel_width)
    kept_by_pair = [(a > pairs_low[p]) & (a < pairs_high[p]) for p in range(PAIRS)]
    kept = ~band_mask(a, low, high) | kept_by_pair[0] | kept_by_pair[1] | kept_by_pair[2]
    assert (kept_by_pair[0] & kept_by_pair[1]).any(), "no cell sits in the overlap"
    assert torch.equal(active, kept.float())
    assert torch.equal(out, torch.where(kept, a, replacement.to(a.dtype)))
    assert not kept_by_pair[1][..., 4].any() and not kept_by_pair[2][..., 2].any(), "a closed pair kept a cell"


def test_multi_gate_with_no_pairs_matches_band_gate():
    a, low, high, replacement, kernel_width = gate_inputs()
    grad_out, grad_active = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16), torch.randn(BATCH, SEQ, NEURONS)
    empty = torch.zeros(0, NEURONS, requires_grad=True)
    results = []
    for gate, extra in [(BandGate, ()), (MultiBandGate, (empty, empty))]:
        lo, hi = low.detach().clone().requires_grad_(), high.detach().clone().requires_grad_()
        out, active = gate.apply(a, lo, hi, *extra, replacement, kernel_width)
        torch.autograd.backward([out, active], [grad_out, grad_active])
        results.append((out, active, lo.grad, hi.grad))
    for single, multi in zip(*results):
        assert torch.equal(single, multi)


def closed_form_union_grads(a, low, high, pairs_low, pairs_high, replacement, kernel_width, grad_out, grad_active):
    """dL/d threshold, one cell at a time: a threshold hears a cell in its kernel only if nothing else keeps it."""
    grad_low, grad_high = torch.zeros(NEURONS), torch.zeros(NEURONS)
    grad_pl, grad_ph = torch.zeros(PAIRS, NEURONS), torch.zeros(PAIRS, NEURONS)
    for b in range(BATCH):
        for s in range(SEQ):
            for n in range(NEURONS):
                v, lo, hi, e = float(a[b, s, n]), float(low[n]), float(high[n]), float(kernel_width[n])
                g = float(grad_out[b, s, n]) * (v - float(replacement[n])) + float(grad_active[b, s, n])
                bounds = [(float(pairs_low[p, n]), float(pairs_high[p, n])) for p in range(PAIRS)]
                in_pair = [pl < v < ph for pl, ph in bounds]
                tail_keeps = not (lo < v < hi)
                if not any(in_pair):
                    if abs(v - lo) < e / 2 and v < hi:
                        grad_low[n] += g / e
                    if abs(v - hi) < e / 2 and v > lo:
                        grad_high[n] -= g / e
                for p, (pl, ph) in enumerate(bounds):
                    if tail_keeps or any(in_pair[q] for q in range(PAIRS) if q != p):
                        continue
                    if abs(v - pl) < e / 2 and v < ph:
                        grad_pl[p, n] -= g / e
                    if abs(v - ph) < e / 2 and v > pl:
                        grad_ph[p, n] += g / e
    return grad_low, grad_high, grad_pl, grad_ph


def test_multi_gate_gradients_match_the_union_closed_form():
    a, low, high, pairs_low, pairs_high, replacement, kernel_width = multi_gate_inputs()
    out, active = MultiBandGate.apply(a, low, high, pairs_low, pairs_high, replacement, kernel_width)
    grad_out = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    grad_active = torch.randn(BATCH, SEQ, NEURONS)
    torch.autograd.backward([out, active], [grad_out, grad_active])
    expected = closed_form_union_grads(
        a, low.detach(), high.detach(), pairs_low.detach(), pairs_high.detach(), replacement, kernel_width,
        grad_out, grad_active,
    )
    assert expected[2].count_nonzero() > 0 and expected[3].count_nonzero() > 0, "no cell fell inside a pair kernel"
    for got, want in zip([low.grad, high.grad, pairs_low.grad, pairs_high.grad], expected):
        assert torch.allclose(got, want, atol=1e-5)


def test_closed_pair_opens_when_keeping_its_cells_helps():
    """Half-width 0 keeps nothing, yet the half-width gradient (d/dhi - d/dlo) points towards opening."""
    a = torch.tensor([-0.05, -0.02, 0.01, 0.04]).view(1, 4, 1).to(torch.bfloat16)
    low, high = torch.tensor([-1.0]), torch.tensor([1.0])
    center = torch.tensor([[0.0]])
    pairs_low, pairs_high = center.clone().requires_grad_(), center.clone().requires_grad_()
    out, active = MultiBandGate.apply(a, low, high, pairs_low, pairs_high, torch.tensor([0.5]), torch.tensor([0.2]))
    assert not active.any()
    grad_active = -torch.ones(1, 4, 1)  # keeping any of these cells lowers the loss
    torch.autograd.backward([out, active], [torch.zeros_like(out), grad_active])
    half_width_grad = pairs_high.grad - pairs_low.grad
    assert half_width_grad.item() < 0, "a gradient step would not open the pair"


def test_pair_start_centers_have_one_per_slice():
    centers = pair_start_centers(10, torch.Size([3, 7]), init_seed=0)
    slice_of_each = (centers * 10).floor()
    assert torch.equal(slice_of_each, torch.arange(10.0).view(10, 1, 1).expand(10, 3, 7))
    assert torch.equal(centers, pair_start_centers(10, torch.Size([3, 7]), init_seed=0))
    assert not torch.equal(centers, pair_start_centers(10, torch.Size([3, 7]), init_seed=1))


class TwoWriterToy(torch.nn.Module):
    """One layer with an MLP writer (4 units) and an attention writer (3 units), each read by a linear projection."""

    def __init__(self):
        super().__init__()
        self.down = torch.nn.Linear(4, 2, bias=False)
        self.o = torch.nn.Linear(3, 2, bias=False)

    def forward(self, mlp_units, attention_units):
        return self.down(mlp_units) + self.o(attention_units)


class ToyAdapter:
    def writer_projection(self, model, layer, writer):
        return model.down if writer == "mlp" else model.o


def test_joint_gate_counts_every_writer_once():
    """Two writers gated in one pass: each is replaced by its own band, and the active share covers both."""
    from ranges.ablation import Poles
    from ranges.learned_bands import ActiveCount, LearnedBands, gated, gated_cells_per_token

    model = TwoWriterToy()
    mlp_poles = Poles([0], torch.full((1, 4), -0.5), torch.full((1, 4), 0.5), torch.zeros(1, 4), "mlp")
    attention_poles = Poles([0], torch.full((1, 3), -1.0), torch.full((1, 3), 1.0), torch.full((1, 3), 0.25), "attention")
    writers = [LearnedBands(mlp_poles, [0], 0.05), LearnedBands(attention_poles, [0], 0.05)]
    mlp_units, attention_units = torch.randn(1, 6, 4), torch.randn(1, 6, 3)
    count = ActiveCount(torch.ones(1, 6, dtype=torch.bool))
    with gated(model, ToyAdapter(), writers, count):
        out = model(mlp_units, attention_units)
    mlp_kept = ~band_mask(mlp_units, torch.tensor(-0.5), torch.tensor(0.5))
    attention_kept = ~band_mask(attention_units, torch.tensor(-1.0), torch.tensor(1.0))
    expected = model.down(torch.where(mlp_kept, mlp_units, 0.0)) + model.o(torch.where(attention_kept, attention_units, 0.25))
    assert torch.allclose(out, expected, atol=1e-6)
    assert gated_cells_per_token(writers) == 7 and count.cells == 6 * 7
    assert float(count.active) == float(mlp_kept.sum() + attention_kept.sum())
