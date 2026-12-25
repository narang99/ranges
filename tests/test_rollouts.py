"""Rollout training on a tiny random Qwen3."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.ablation import MeanAblation, Poles
from ranges.config import BandTraining, Qwen3Model, RolloutTraining
from ranges.learned_bands import LearnedBands, backward_batch, backward_with_attention, summed_pattern_kl, train
from ranges.models import adapter_for
from ranges.rollouts import (
    continue_bands,
    corpus_batch,
    rollout_batch,
    rollout_sparsity_weight,
    rollout_window_eps,
    train_on_rollouts,
    write_rollouts,
)

UNITS, LAYERS, END = 24, [0, 1], 49
ADAPTER = adapter_for(Qwen3Model(dtype="float32"))


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=UNITS, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=8, initializer_range=0.3)
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def constant_poles(low: float, high: float) -> Poles:
    shape = (len(LAYERS), UNITS)
    return Poles(LAYERS, torch.full(shape, low), torch.full(shape, high), torch.zeros(shape))


def prompts(rows: int) -> torch.Tensor:
    return torch.randint(0, END, (rows, 6), generator=torch.Generator().manual_seed(1))


def test_reads_only_generated_tokens_up_to_the_first_end():
    written = torch.tensor([[1, 2, 3, 4, 5], [1, 2, END, END, END]])
    batch = rollout_batch(written, prompt_tokens=2, end_token=END)
    assert batch.read.tolist() == [[False, True, True, True, False], [False, True, False, False, False]]
    assert batch.attention_mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]


def test_continued_bands_start_at_the_trained_thresholds():
    trained = constant_poles(-0.03, 0.07)
    bands = continue_bands(constant_poles(-0.5, 1.5), trained, LAYERS, eps=0.05)
    assert torch.allclose(bands.low(), trained.low) and torch.allclose(bands.high(), trained.high)


def test_greedy_rollout_is_the_gated_models_own_argmax(model):
    """Token by token against the evaluation hooks, without a cache."""
    trained = constant_poles(-0.05, 0.05)
    bands = continue_bands(constant_poles(-0.5, 1.5), trained, LAYERS, eps=0.05)
    written = write_rollouts(model, ADAPTER, bands, prompts(2), 5, greedy_rows=2, end_token=END)
    for row, prompt in zip(written, prompts(2)):
        ids = prompt
        for _ in range(5):
            with MeanAblation(trained, LAYERS).applied(model, ADAPTER):
                ids = torch.cat([ids, model(input_ids=ids[None]).logits[0, -1].argmax()[None]])
            if ids[-1] == END:
                break
        assert row[: len(ids)].tolist() == ids.tolist()


@pytest.mark.parametrize("writer", ["gated", "intact"])
def test_training_lowers_the_kl(model, writer):
    cfg = RolloutTraining(writer_model=writer, prompt_tokens=6, rollout_tokens=8, steps=60, sparsity_weight=0, lr=0.02,
                          warmup_steps=5, eps=0.2, validate_every=60, micro_batch=8)
    bands = continue_bands(constant_poles(-0.5, 1.5), constant_poles(-0.1, 0.1), LAYERS, cfg.eps)
    _, checks = train_on_rollouts(model, ADAPTER, bands, prompts(64)[8:], prompts(64)[:8], END, cfg)
    assert checks[-1].intact_text_kl < 0.7 * checks[0].intact_text_kl


def test_pattern_kl_matches_the_formula():
    p, q = torch.tensor([[[[1.0, 0.0], [0.5, 0.5]]]]), torch.tensor([[[[1.0, 0.0], [0.9, 0.1]]]])
    expected = 0.5 * torch.log(torch.tensor(0.5 / 0.9)) + 0.5 * torch.log(torch.tensor(0.5 / 0.1))
    assert torch.allclose(summed_pattern_kl([p], [q], torch.tensor([[1, 1]])), expected)
    assert float(summed_pattern_kl([p], [q], torch.tensor([[1, 0]]))) == 0  # the padded query does not count


def rollout_config(**changes) -> RolloutTraining:
    base = dict(writer_model="gated", prompt_tokens=6, rollout_tokens=8, steps=60, sparsity_weight=0, lr=0.02, warmup_steps=5,
                eps=0.2, validate_every=60, micro_batch=2)
    return RolloutTraining(**(base | changes))


def test_attention_term_at_weight_zero_gives_the_plain_gradient(model):
    batch = rollout_batch(torch.randint(0, END, (4, 14), generator=torch.Generator().manual_seed(2)), 6, END)
    gradients = []
    for plain in (True, False):
        bands = continue_bands(constant_poles(-0.5, 1.5), constant_poles(-0.1, 0.1), LAYERS, 0.2)
        if plain:
            backward_batch(model, ADAPTER, bands, batch, 4.0, 2)
        else:
            backward_with_attention(model, ADAPTER, bands, batch, 4.0, 0.0, 2)
        gradients.append(torch.stack([bands.d_lo.grad, bands.d_hi.grad]))
    assert gradients[0].abs().max() > 0
    assert torch.allclose(*gradients, atol=1e-5)


def test_attention_weight_brings_the_patterns_closer(model):
    ends = []
    windows = torch.randint(0, END, (64, 14), generator=torch.Generator().manual_seed(3))
    for weight in (0, 30):
        bands = continue_bands(constant_poles(-0.5, 1.5), constant_poles(-0.1, 0.1), LAYERS, 0.2)
        cfg = rollout_config(writer_model="corpus", attention_weight=weight, sparsity_weight=1)
        _, checks = train_on_rollouts(model, ADAPTER, bands, windows, prompts(8), END, cfg)
        ends.append(checks[-1].attention_kl)
    assert ends[1] < ends[0]


def test_open_start_training_with_attention_ends_with_closer_patterns(model):
    windows = torch.randint(0, END, (32, 14), generator=torch.Generator().manual_seed(4))
    batches = [corpus_batch(rows) for rows in windows.split(8)]
    ends = []
    for weight in (0, 30):
        bands = LearnedBands(constant_poles(-0.5, 1.5), LAYERS, 0.2, start_open=True)
        cfg = BandTraining(sparsity_weight=2, attention_weight=weight, lr=0.02, eps=0.2, epochs=15, micro_batch=4, start_open=True)
        steps = train(model, ADAPTER, bands, batches, cfg)
        assert steps[0].active_share > 0.99
        ends.append(sum(backward_with_attention(model, ADAPTER, bands, b, 0.0, 0.0)[2] for b in batches))
    assert ends[1] < ends[0]


def test_open_start_schedules_repeat_the_band_training_schedules():
    cfg = rollout_config(eps=0.02, eps_start=0.4, eps_anneal_steps=10, sparsity_weight=4, sparsity_ramp_steps=10)
    assert rollout_window_eps(cfg, 0) == pytest.approx(0.4)
    assert rollout_window_eps(cfg, 5) == pytest.approx((0.4 * 0.02) ** 0.5)
    assert rollout_window_eps(cfg, 50) == pytest.approx(0.02)
    assert [rollout_sparsity_weight(cfg, s) for s in (0, 5, 10, 99)] == pytest.approx([0, 2, 4, 4])
