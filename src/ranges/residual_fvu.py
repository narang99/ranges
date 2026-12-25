"""How far the gated model's residual stream is from the intact one, at a few checkpoint layers.

- FVU of a checkpoint: squared error per token, over the variance per token of the intact stream.
- The stream is read after the next layer's input norm (the final norm after the last layer). That is what the next
  heads read, and the norm keeps a few very large dimensions from setting the whole value.
- Every gate up to the checkpoint is on, so errors add up across layers. The FVU of a single MLP on intact inputs misses that.
- The first token of each window is left out. Its norm is an outlier.
- The variances come from one intact pass over the training text and then stay fixed. The loss is then a plain sum over
  tokens, so micro-batches add up to the gradient of the whole batch.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float
from torch import Tensor, nn
from transformers import PreTrainedModel

from .ablation import ReadBatch
from .models import hooks

Residual = Float[Tensor, "batch seq d_model"]


def norm_after(model: PreTrainedModel, layer: int) -> nn.Module:
    """The norm that reads the residual stream right after `layer`."""
    layers = model.model.layers
    if not 0 <= layer < len(layers):
        raise ValueError(f"Checkpoint layer {layer} is outside the model's {len(layers)} layers")
    return model.model.norm if layer == len(layers) - 1 else layers[layer + 1].input_layernorm


@contextmanager
def recorded_residuals(model: PreTrainedModel, layers: list[int]) -> Iterator[dict[int, Residual]]:
    """The normed residual stream after each of `layers`, from the forward pass run inside the context."""
    seen: dict[int, Residual] = {}

    def keep(layer: int):
        def hook(_module, _args, out):
            seen[layer] = out

        return hook

    with hooks([norm_after(model, layer).register_forward_hook(keep(layer)) for layer in layers]):
        yield seen


def after_first_token(batch: ReadBatch) -> Bool[Tensor, "batch seq"]:
    """Real tokens, without the first one of each window."""
    return batch.attention_mask.bool() & (batch.attention_mask.cumsum(1) > 1)


@dataclass
class ResidualCheckpoints:
    layers: list[int]
    variance: Float[Tensor, " checkpoint"]
    """Squared distance to the mean token of the intact stream, per token."""

    def compared_tokens(self, batch: ReadBatch) -> int:
        return int(after_first_token(batch).sum())

    def summed_fvu(
        self, intact: dict[int, Residual], other: dict[int, Residual], batch: ReadBatch
    ) -> Float[Tensor, " checkpoint"]:
        """FVU per checkpoint, summed over the compared tokens. Divide by their number for the mean."""
        tokens = after_first_token(batch)
        errors = [(other[layer].float() - intact[layer].float())[tokens].pow(2).sum() for layer in self.layers]
        return torch.stack(errors) / self.variance


@torch.no_grad()
def residual_checkpoints(model: PreTrainedModel, batches: list[ReadBatch], layers: list[int]) -> ResidualCheckpoints:
    """Measures the variance of the intact stream at each checkpoint, over all of `batches`."""
    count = 0
    total = {layer: 0.0 for layer in layers}
    squares = {layer: 0.0 for layer in layers}
    for batch in batches:
        tokens = after_first_token(batch)
        with recorded_residuals(model, layers) as seen:
            model.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        count += int(tokens.sum())
        for layer in layers:
            values = seen[layer][tokens].float()
            total[layer] = total[layer] + values.sum(0)
            squares[layer] = squares[layer] + values.pow(2).sum()
    variance = [squares[layer] / count - (total[layer] / count).pow(2).sum() for layer in layers]
    return ResidualCheckpoints(layers, torch.stack(variance))
