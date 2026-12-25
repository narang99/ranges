"""The residual stream term of band training, on a tiny random Qwen3."""

import pytest
import torch
from pydantic import ValidationError
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.ablation import MeanAblation, Poles, ReadBatch
from ranges.config import BandTraining, Qwen3Model
from ranges.learned_bands import LearnedBands, backward_batch, backward_with_residual, train
from ranges.models import adapter_for
from ranges.residual_fvu import residual_checkpoints

UNITS, LAYERS, CHECKPOINTS = 24, [0, 1, 2], [0, 2]
ADAPTER = adapter_for(Qwen3Model(dtype="float32"))


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=UNITS, num_hidden_layers=3, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=8, initializer_range=0.3)
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def constant_poles(low: float, high: float) -> Poles:
    shape = (len(LAYERS), UNITS)
    return Poles(LAYERS, torch.full(shape, low), torch.full(shape, high), torch.zeros(shape))


def padded_batch(seed: int) -> ReadBatch:
    """Four windows of 12 tokens. The last one has 7 real tokens."""
    ids = torch.randint(0, 50, (4, 12), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(ids)
    mask[-1, 7:] = 0
    read = torch.zeros_like(mask, dtype=torch.bool)
    read[:, :-1] = mask[:, 1:].bool()
    return ReadBatch(ids, mask, read)


def closed_bands(half_width: float) -> LearnedBands:
    return LearnedBands(constant_poles(-half_width, half_width), LAYERS, eps=0.2)


def test_fvu_matches_a_direct_calculation_on_hidden_states(model):
    batch = padded_batch(1)
    checkpoints = residual_checkpoints(model, [batch], CHECKPOINTS)
    _, _, fvu = backward_with_residual(model, ADAPTER, closed_bands(0.1), batch, 0.0, 1.0, checkpoints)

    inputs = dict(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True)
    intact = model(**inputs).hidden_states
    with MeanAblation(constant_poles(-0.1, 0.1), LAYERS).applied(model, ADAPTER):
        gated = model(**inputs).hidden_states
    compared = batch.attention_mask.bool()
    compared[:, 0] = False
    # hidden_states[i + 1] is the stream after layer i. After the last layer it already holds the final norm.
    norms = {0: model.model.layers[1].input_layernorm, 2: torch.nn.Identity()}
    for layer, value in zip(CHECKPOINTS, fvu):
        x, y = (norms[layer](states[layer + 1])[compared] for states in (gated, intact))
        expected = (x - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum()
        assert value > 0.001
        assert value == pytest.approx(float(expected), rel=1e-4)


def test_weight_zero_gives_the_plain_gradient_and_micro_batches_add_up(model):
    batch = padded_batch(2)
    checkpoints = residual_checkpoints(model, [batch, padded_batch(3)], CHECKPOINTS)

    def gradient(weight: float | None, micro_batch: int | None) -> torch.Tensor:
        bands = closed_bands(0.1)
        if weight is None:
            backward_batch(model, ADAPTER, bands, batch, 4.0, micro_batch)
        else:
            backward_with_residual(model, ADAPTER, bands, batch, 4.0, weight, checkpoints, micro_batch)
        return torch.stack([bands.d_lo.grad, bands.d_hi.grad])

    assert torch.allclose(gradient(None, 2), gradient(0.0, 2), atol=1e-5)
    assert torch.allclose(gradient(5.0, None), gradient(5.0, 1), atol=1e-4)
    assert (gradient(0.0, 2) - gradient(5.0, 2)).abs().max() > 5e-4  # 50 times the tolerance of the first check


def test_a_checkpoint_gives_no_gradient_to_later_layers(model):
    batch = padded_batch(4)
    checkpoints = residual_checkpoints(model, [batch], [1])
    gradients = []
    for weight in (0.0, 5.0):
        bands = closed_bands(0.1)
        backward_with_residual(model, ADAPTER, bands, batch, 0.0, weight, checkpoints)
        gradients.append(torch.stack([bands.d_lo.grad, bands.d_hi.grad], 1))
    changed = (gradients[1] - gradients[0]).abs().amax((1, 2))
    assert changed[0] > 1e-3 and changed[1] > 1e-3
    assert changed[2] < 1e-5


def test_open_start_training_with_the_term_ends_closer_to_the_intact_stream(model):
    batches = [padded_batch(seed) for seed in range(5, 9)]
    checkpoints = residual_checkpoints(model, batches, CHECKPOINTS)
    ends = []
    for changes in ({}, {"residual_weight": 10, "residual_layers": CHECKPOINTS}):
        bands = LearnedBands(constant_poles(-0.5, 0.5), LAYERS, 0.2, start_open=True)
        cfg = BandTraining(sparsity_weight=2, lr=0.02, eps=0.2, epochs=15, micro_batch=2, start_open=True, **changes)
        steps = train(model, ADAPTER, bands, batches, cfg)
        assert steps[0].active_share > 0.99
        ends.append(sum(sum(backward_with_residual(model, ADAPTER, bands, b, 0.0, 0.0, checkpoints)[2]) for b in batches))
    assert len(steps[-1].residual_fvu) == len(CHECKPOINTS)
    assert ends[1] < ends[0]


def test_config_wants_weight_and_layers_together():
    with pytest.raises(ValidationError):
        BandTraining(sparsity_weight=4, residual_weight=2)
    with pytest.raises(ValidationError):
        BandTraining(sparsity_weight=4, residual_weight=2, residual_layers=[4], attention_weight=1)
