"""A tiny random Qwen3 and a padded batch. No test downloads a model or data."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.batching import ReadBatch, text_batches
from ranges.config import Writer
from ranges.poles import layer_activations, quantiles_per_neuron
from ranges.thresholds import Bands

VOCABULARY = 128
LAYERS = 2
UNITS = {"mlp": 64, "attention": 32}


@pytest.fixture
def model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCABULARY,
        hidden_size=32,
        intermediate_size=UNITS["mlp"],
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        initializer_range=0.3,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


@pytest.fixture
def windows() -> list[list[int]]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, VOCABULARY, (length,), generator=generator).tolist() for length in (12, 9, 12, 7)]


@pytest.fixture
def batch(windows) -> ReadBatch:
    return next(text_batches(windows, pad_id=0, batch_size=len(windows), device="cpu"))


@pytest.fixture
def poles_of(model, windows):
    """The p5 to p95 band and median of a writer, measured on `windows`."""

    def measure(writer: Writer = "mlp", layers: tuple[int, ...] = (0, 1)) -> Bands:
        rows = [
            quantiles_per_neuron(layer_activations(model, windows, layer, writer, 0, 2), [0.05, 0.95, 0.5]) for layer in layers
        ]
        low, high, median = torch.stack(rows, dim=1)
        return Bands(list(layers), low, high, median, writer)

    return measure
