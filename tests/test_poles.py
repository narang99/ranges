import pytest
import torch

from ranges.poles import (
    NEURON_CHUNK,
    layer_activations,
    percentile_from_grid,
    percentile_levels,
    quantiles_per_neuron,
)


def test_quantiles_are_the_kth_smallest_value_per_neuron():
    activations = torch.randn(1000, NEURON_CHUNK + 7).half()
    quantiles = quantiles_per_neuron(activations, [0.03, 0.97])
    for row, k in enumerate((30, 970)):
        torch.testing.assert_close(quantiles[row], activations.float().kthvalue(k, dim=0).values)


def test_mlp_activations_are_the_down_projection_input_at_real_tokens(model, windows):
    got = layer_activations(model, windows, 0, "mlp", 0, 3)
    block, captured = model.model.layers[0], []
    handle = block.mlp.register_forward_pre_hook(lambda _module, args: captured.append(args[0][0]))
    for window in windows:
        model(input_ids=torch.tensor([window]))
    handle.remove()
    x = torch.cat(captured)
    expected = block.mlp.act_fn(block.mlp.gate_proj(x)) * block.mlp.up_proj(x)
    torch.testing.assert_close(got, expected.half(), atol=2e-3, rtol=2e-3)


def test_percentile_levels_cover_0_to_100():
    levels = percentile_levels(0.5)
    assert len(levels) == 201 and levels[0] == 0 and levels[-1] == 100 and levels[131] == 65.5


def test_percentile_from_grid_interpolates_and_clamps():
    levels = torch.tensor([0.0, 50.0, 100.0])
    grid = torch.tensor([[0.0, 10.0], [1.0, 20.0], [3.0, 40.0]])
    values = torch.tensor([[0.5, 30.0], [-1.0, 50.0], [1.0, 10.0]])
    expected = torch.tensor([[25.0, 75.0], [0.0, 100.0], [50.0, 0.0]])
    torch.testing.assert_close(percentile_from_grid(levels, grid, values), expected)


def test_percentile_from_grid_inverts_the_quantiles():
    activations = torch.arange(1001.0)[:, None]
    levels = percentile_levels(0.5)
    grid = quantiles_per_neuron(activations, (levels / 100).tolist())
    assert float(percentile_from_grid(levels, grid, torch.tensor([[655.0]]))) == pytest.approx(65.5, abs=0.15)
