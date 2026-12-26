"""Transcoder replacement on a tiny random model."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.transcoders import Transcoder, TranscoderReplacement


def random_weights(d_model: int = 8, features: int = 20) -> dict[str, torch.Tensor]:
    return {"W_enc": torch.randn(features, d_model), "W_dec": torch.randn(features, d_model),
            "b_enc": torch.randn(features), "b_dec": torch.randn(d_model)}


@pytest.fixture
def model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=30, hidden_size=8, intermediate_size=12, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1, head_dim=4)).eval()


def test_transcoder_matches_its_formula():
    weights, inputs = random_weights(), torch.randn(2, 3, 8)
    transcoder = Transcoder(weights, "cpu")
    features = (inputs @ weights["W_enc"].T + weights["b_enc"]).clamp(min=0)
    torch.testing.assert_close(transcoder.decode(transcoder.encode(inputs)), features @ weights["W_dec"] + weights["b_dec"])


def test_extra_weights_are_refused():
    with pytest.raises(ValueError):
        Transcoder(random_weights() | {"W_skip": torch.zeros(8, 8)}, "cpu")


@torch.no_grad()
def test_replacement_changes_the_model_and_the_error_restores_it(model):
    ids = torch.randint(30, (2, 5))
    transcoders = [Transcoder(random_weights(), "cpu") for _ in range(2)]
    intact = model(ids).logits
    with TranscoderReplacement(transcoders).applied(model):
        replaced = model(ids).logits
    with TranscoderReplacement(transcoders, add_error=True).applied(model):
        restored = model(ids).logits
    assert (replaced - intact).abs().max() > 1e-3
    torch.testing.assert_close(restored, intact, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_active_features_are_counted_at_real_tokens(model):
    replacement = TranscoderReplacement([Transcoder(random_weights(), "cpu") for _ in range(2)])
    replacement.tokens = torch.tensor([[True, True, False], [True, False, False]])
    with replacement.applied(model):
        model(torch.randint(30, (2, 3)))
    assert [torch.cat(counts).shape for counts in replacement.active] == [(3,), (3,)]


@torch.no_grad()
def test_chunks_do_not_change_the_output(model):
    ids = torch.randint(30, (2, 5))
    transcoders = [Transcoder(random_weights(), "cpu") for _ in range(2)]
    logits = []
    for chunk in (1024, 3):
        with TranscoderReplacement(transcoders, chunk=chunk).applied(model):
            logits.append(model(input_ids=ids).logits)
    torch.testing.assert_close(*logits)


@torch.no_grad()
def test_first_real_token_stays_intact_under_left_padding(model):
    """Row 1 has two pad tokens. Its first real token must match the intact model, and its later tokens must not."""
    ids = torch.randint(30, (2, 5))
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    replacement = TranscoderReplacement([Transcoder(random_weights(), "cpu") for _ in range(2)], keep_first_token=True)
    intact = model(input_ids=ids, attention_mask=mask).logits
    with replacement.applied(model):
        replaced = model(input_ids=ids, attention_mask=mask).logits
    for row, first in enumerate((0, 2)):
        torch.testing.assert_close(replaced[row, first], intact[row, first])
        assert (replaced[row, first + 1] - intact[row, first + 1]).abs().max() > 1e-3


@torch.no_grad()
def test_generation_with_a_cache_matches_full_passes(model):
    ids = torch.randint(30, (1, 4))
    replacement = TranscoderReplacement([Transcoder(random_weights(), "cpu") for _ in range(2)], keep_first_token=True)
    with replacement.applied(model):
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False, eos_token_id=None)
        full = model(input_ids=generated).logits.argmax(-1)
    assert generated[0, 4:].tolist() == full[0, 3:-1].tolist()


@torch.no_grad()
def test_padded_generation_matches_the_row_alone(model):
    ids = torch.randint(30, (2, 6))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
    replacement = TranscoderReplacement([Transcoder(random_weights(), "cpu") for _ in range(2)], keep_first_token=True)
    settings = {"max_new_tokens": 5, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
    with replacement.applied(model):
        batch = model.generate(input_ids=ids, attention_mask=mask, **settings)
        alone = model.generate(input_ids=ids[1:, 2:], attention_mask=mask[1:, 2:], **settings)
    assert batch[1, 6:].tolist() == alone[0, 4:].tolist()
