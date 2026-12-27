import torch

from ranges.poles import (
    NEURON_CHUNK,
    layer_activations,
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
