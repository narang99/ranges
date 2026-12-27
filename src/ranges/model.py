"""Qwen3 loading, and access to the writer activations of a layer.

A writer is a block whose output projection adds to the residual stream. Its activations are that projection's input:
- `mlp`: the input of `mlp.down_proj`, one value per MLP neuron;
- `attention`: the input of `self_attn.o_proj`, one value per head channel.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase, Qwen3ForCausalLM

from .config import ModelConfig, Writer

Activations = Float[Tensor, "batch seq neuron"]
Residual = Float[Tensor, "batch seq d_model"]


def resolved_dtype(cfg: ModelConfig, device: str) -> torch.dtype:
    if cfg.dtype != "auto":
        return getattr(torch, cfg.dtype)
    return torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16


def load_model(cfg: ModelConfig, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3ForCausalLM.from_pretrained(
        cfg.name, revision=cfg.revision, dtype=resolved_dtype(cfg, device), device_map=device
    )
    return model.eval(), tokenizer


def writer_projection(model: PreTrainedModel, layer: int, writer: Writer) -> nn.Linear:
    block = model.model.layers[layer]
    match writer:
        case "mlp":
            return block.mlp.down_proj
        case "attention":
            return block.self_attn.o_proj


@contextmanager
def hooks(handles: list[RemovableHandle]) -> Iterator[None]:
    """Remove `handles` on exit, also after an exception."""
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def rewritten_activations(
    model: PreTrainedModel,
    writer: Writer,
    layers: list[int],
    rewrite: Callable[[Activations, int], Activations],
) -> Iterator[None]:
    """Every forward pass inside the context reads `rewrite(activations, row)`, with `row` the position in `layers`."""

    def pre_hook(row: int):
        return lambda _module, args: (rewrite(args[0], row),)

    with hooks(
        [writer_projection(model, layer, writer).register_forward_pre_hook(pre_hook(row)) for row, layer in enumerate(layers)]
    ):
        yield


@contextmanager
def rewritten_outputs(
    model: PreTrainedModel,
    writer: Writer,
    layers: list[int],
    rewrite: Callable[[Residual, int], Residual],
) -> Iterator[None]:
    """Like `rewritten_activations`, for what the writer's projection adds to the residual stream."""

    def hook(row: int):
        return lambda _module, _args, output: rewrite(output, row)

    with hooks([writer_projection(model, layer, writer).register_forward_hook(hook(row)) for row, layer in enumerate(layers)]):
        yield


@contextmanager
def captured_writers(
    model: PreTrainedModel, writer: Writer, layers: list[int]
) -> Iterator[dict[int, tuple[Activations, Residual]]]:
    """Layer to (activations, projected output) of the last forward pass inside the context."""
    seen: dict[int, tuple[Activations, Residual]] = {}

    def keep(layer: int):
        def hook(_module, args, output) -> None:
            seen[layer] = (args[0], output)

        return hook

    with hooks([writer_projection(model, layer, writer).register_forward_hook(keep(layer)) for layer in layers]):
        yield seen
