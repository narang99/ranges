"""The trainer: its schedules, its gradient under micro-batches, and that a saved gate scores what was trained."""

import math

import pytest
import torch

import ranges.training as training
from ranges.ablation import BandAblation, KeptCount
from ranges.batching import text_batches
from ranges.config import BandTraining
from ranges.gate import LearnedBands
from ranges.metrics import next_token_log_probs
from ranges.thresholds import Bands, load_bands
from ranges.training import accumulate_gradient, lr_factor, scheduled_values, train


def test_lr_warms_up_then_follows_a_cosine_to_zero():
    assert [lr_factor(b, 7, 2) for b in range(7)] == pytest.approx([0.5, 1.0, 1.0, (2 + 2**0.5) / 4, 0.5, (2 - 2**0.5) / 4, 0])


def test_sparsity_weight_ramps_and_kernel_shrinks_geometrically():
    cfg = BandTraining(
        sparsity_weight=4, sparsity_ramp_epochs=2, kernel_width=0.05, kernel_width_start=0.8, kernel_anneal_epochs=2
    )
    at = [scheduled_values(cfg, batch, batches_per_epoch=5) for batch in (0, 5, 10, 30)]
    assert [values.sparsity_weight for values in at] == [0.0, 2.0, 4.0, 4.0]
    assert [values.kernel_width for values in at] == pytest.approx([0.8, math.sqrt(0.8 * 0.05), 0.05, 0.05])


def test_no_ramp_starts_at_the_final_values():
    cfg = BandTraining(sparsity_weight=4, sparsity_ramp_epochs=0, kernel_width=0.05, kernel_anneal_epochs=0)
    values = scheduled_values(cfg, 0, 5)
    assert values.sparsity_weight == 4 and values.kernel_width == pytest.approx(0.05)


def moved_bands(poles: Bands) -> LearnedBands:
    """A gate part-way through training, so it replaces some values."""
    bands = LearnedBands(poles)
    with torch.no_grad():
        bands.low_offset.fill_(-0.2)
        bands.high_offset.fill_(0.3)
    return bands


@pytest.mark.parametrize("writer", ["mlp", "attention"])
def test_micro_batches_give_the_gradient_of_the_whole_batch(model, batch, poles_of, writer):
    results = []
    for size in (None, 1):
        bands = moved_bands(poles_of(writer))
        values = accumulate_gradient(model, bands, batch, 2.0, 0.2, size)
        results.append((values, bands.low_offset.grad, bands.high_offset.grad))
    (whole_values, *whole_grads), (micro_values, *micro_grads) = results
    assert micro_values == pytest.approx(whole_values, rel=1e-5)
    for whole, micro in zip(whole_grads, micro_grads, strict=True):
        assert whole.count_nonzero()
        torch.testing.assert_close(micro, whole, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("writer", ["mlp", "attention"])
def test_a_saved_gate_scores_exactly_what_was_trained(model, windows, poles_of, tmp_path, writer):
    batches = list(text_batches(windows, 0, 2, "cpu"))
    bands = LearnedBands(poles_of(writer))
    cfg = BandTraining(epochs=6, lr=0.05, sparsity_weight=4, sparsity_ramp_epochs=1, kernel_width_start=1.0)
    epochs_seen = []
    steps = train(model, bands, batches, cfg, epochs_seen.append)
    assert epochs_seen == [1, 2, 3, 4, 5, 6] and len(steps) == 12
    assert steps[0].kept_share == 1.0 and steps[0].kl == 0.0, "the open start is not the intact model"
    assert steps[-1].kept_share < 0.9

    bands.save(tmp_path / "thresholds.safetensors")
    arm = BandAblation(load_bands(tmp_path / "thresholds.safetensors", writer, "cpu"))
    count = KeptCount(batches[0].real_tokens())
    with torch.no_grad(), bands.applied(model, count, kernel_width=0.02):
        trained = next_token_log_probs(model, batches[0])
    with arm.applied(model):
        evaluated = next_token_log_probs(model, batches[0])
    assert torch.equal(trained, evaluated)


@pytest.fixture
def fixed_gradients(monkeypatch):
    """Batch i adds its own fixed gradient instead of running the model. Records the kernel width it saw."""
    kernel_widths = []

    def accumulate(model, bands, batch, sparsity_weight, kernel_width, micro_batch_size):
        kernel_widths.append(kernel_width)
        gradient = batch.input_ids[:1].float()
        for parameter, sign in ((bands.low_offset, 1), (bands.high_offset, -1)):
            parameter.grad = sign * gradient + (0 if parameter.grad is None else parameter.grad)
        return 0.0, 0.0

    monkeypatch.setattr(training, "accumulate_gradient", accumulate)
    return kernel_widths


def toy_bands() -> LearnedBands:
    return LearnedBands(Bands([0], -torch.ones(1, 3), torch.ones(1, 3), torch.zeros(1, 3)))


def toy_batches(*gradients: list[int]):
    return [next(text_batches([gradient], 0, 1, "cpu")) for gradient in gradients]


def test_early_batches_average_into_one_step(fixed_gradients):
    model = torch.nn.Linear(1, 1)
    settings = dict(sparsity_weight=1, lr=0.1, epochs=1, warmup_epochs=0, early_epochs=1)
    averaged, single = toy_bands(), toy_bands()
    steps = train(model, averaged, toy_batches([1, 5, 2], [3, 1, 2]), BandTraining(**settings, early_batches_per_step=2))
    train(model, single, toy_batches([2, 3, 2]), BandTraining(**settings, early_batches_per_step=1))
    assert len(steps) == 2, "one Step is logged per batch"
    assert averaged.low_offset.count_nonzero() == 3
    torch.testing.assert_close(averaged.low_offset, single.low_offset)


def test_early_averaging_ends_and_the_schedule_is_set_per_optimizer_step(fixed_gradients):
    cfg = BandTraining(
        sparsity_weight=1, epochs=2, early_epochs=1, early_batches_per_step=2, kernel_width_start=0.8, kernel_anneal_epochs=2
    )
    train(torch.nn.Linear(1, 1), toy_bands(), toy_batches([1, 1, 1], [1, 1, 1]), cfg)
    per_batch = [scheduled_values(cfg, batch, 2).kernel_width for batch in range(4)]
    assert fixed_gradients == [per_batch[0], per_batch[0], per_batch[2], per_batch[3]]
