"""The trainer's warmup, gradient-window annealing and early batch averaging."""

import math
from types import SimpleNamespace

import pytest
import torch

import ranges.learned_bands as learned_bands
from ranges.ablation import Poles
from ranges.config import BandTraining
from ranges.learned_bands import LearnedBands, lr_factor, scheduled_lr_factor, window_eps


def test_no_warmup_is_the_plain_schedule():
    assert [scheduled_lr_factor("linear", s, 5, 0) for s in range(5)] == [lr_factor("linear", s, 5) for s in range(5)]


def test_warmup_ramps_then_runs_the_schedule_over_the_rest():
    values = [scheduled_lr_factor("linear", s, 6, 2) for s in range(6)]
    assert values == pytest.approx([0.5, 1.0, 1.0, 2 / 3, 1 / 3, 0.0])


def test_window_shrinks_geometrically_from_start_to_eps():
    cfg = BandTraining(start=0, stop=1, sparsity_weight=1.0, eps=0.05, eps_start=0.8, eps_anneal_epochs=2)
    batches_per_epoch = 5  # anneal over 10 batches
    assert math.isclose(window_eps(cfg, 0, batches_per_epoch), 0.8)
    assert math.isclose(window_eps(cfg, 5, batches_per_epoch), math.sqrt(0.8 * 0.05))
    assert math.isclose(window_eps(cfg, 10, batches_per_epoch), 0.05)
    assert math.isclose(window_eps(cfg, 50, batches_per_epoch), 0.05)
    assert window_eps(BandTraining(start=0, stop=1, sparsity_weight=1.0, eps=0.05), 0, 5) == 0.05


FROZEN = torch.nn.Linear(1, 1)
"""Stands in for the model: `train` only freezes it; the patched `backward_batch` never runs it."""


def toy_bands() -> LearnedBands:
    poles = Poles([0], torch.full((1, 3), -1.0), torch.full((1, 3), 1.0), torch.zeros(1, 3), "mlp")
    return LearnedBands(poles, [0], 0.05)


def fake_batch(grad: list[float]):
    return SimpleNamespace(grad=torch.tensor([grad]), read=torch.ones(1, dtype=torch.bool))


@pytest.fixture
def fixed_gradients(monkeypatch):
    """Each batch adds its own fixed gradient to `d_lo` (and minus it to `d_hi`), and records the eps it saw."""
    seen_eps = []

    def backward_batch(model, adapter, bands, batch, sparsity_weight, micro_batch=None):
        for b in learned_bands.as_writers(bands):
            seen_eps.append(b.eps)
            b.d_lo.grad = batch.grad.clone() if b.d_lo.grad is None else b.d_lo.grad + batch.grad
            b.d_hi.grad = -batch.grad.clone() if b.d_hi.grad is None else b.d_hi.grad - batch.grad
        zero = torch.tensor(0.0)
        return zero, zero, zero

    monkeypatch.setattr(learned_bands, "backward_batch", backward_batch)
    return seen_eps


def test_early_batches_average_into_one_step(fixed_gradients):
    """Two batches averaged into one Adam step land where one step on their mean gradient lands."""
    cfg = BandTraining(start=0, stop=1, sparsity_weight=1.0, lr=0.1, epochs=1, early_batches=2, early_epochs=1)
    averaged = toy_bands()
    steps = learned_bands.train(FROZEN, None, averaged, [fake_batch([1.0, -3.0, 0.5]), fake_batch([3.0, 1.0, -0.5])], cfg)
    single = toy_bands()
    learned_bands.train(FROZEN, None, single, [fake_batch([2.0, -1.0, 0.0])], cfg.model_copy(update={"early_batches": 1}))
    assert len(steps) == 2, "one Step is still logged per batch"
    assert torch.allclose(averaged.d_lo, single.d_lo) and torch.allclose(averaged.d_hi, single.d_hi)
    assert not torch.equal(averaged.d_lo, torch.zeros_like(averaged.d_lo))


def test_early_averaging_ends_after_early_epochs(fixed_gradients):
    """Epoch 0 takes one averaged step, epoch 1 one step per batch: three Adam steps from four batches."""
    cfg = BandTraining(start=0, stop=1, sparsity_weight=1.0, lr=0.1, epochs=2, early_batches=2, early_epochs=1)
    bands = toy_bands()
    batches = [fake_batch([1.0, 1.0, 1.0]), fake_batch([1.0, 1.0, 1.0])]
    learned_bands.train(FROZEN, None, bands, batches, cfg)
    # A constant gradient moves Adam by about lr per step, so three steps move d_lo by about -0.3.
    assert torch.allclose(bands.d_lo, torch.full_like(bands.d_lo, -0.3), atol=1e-6)


def test_fractional_early_epochs_end_mid_epoch(fixed_gradients):
    """early_epochs 1.5 of 4 batches is the first 6 batches: 3 averaged steps, then 2 single steps. 5 steps in all."""
    cfg = BandTraining(start=0, stop=1, sparsity_weight=1.0, lr=0.1, epochs=2, early_batches=2, early_epochs=1.5)
    bands = toy_bands()
    batches = [fake_batch([1.0, 1.0, 1.0])] * 4
    learned_bands.train(FROZEN, None, bands, batches, cfg)
    assert torch.allclose(bands.d_lo, torch.full_like(bands.d_lo, -0.5), atol=1e-6)


def test_window_is_set_before_each_optimizer_step(fixed_gradients):
    cfg = BandTraining(start=0, stop=1, sparsity_weight=1.0, epochs=2, eps=0.05, eps_start=0.8, eps_anneal_epochs=1)
    learned_bands.train(FROZEN, None, toy_bands(), [fake_batch([1.0, 1.0, 1.0])] * 2, cfg)
    expected = [window_eps(cfg, b, 2) for b in range(4)]
    assert fixed_gradients == pytest.approx(expected)
