"""Calibration: per-neuron percentiles of the writer activations at real tokens ("poles")."""

import torch
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import Batch, batches
from .config import Writer
from .model import Activations, hooks, writer_projection

NEURON_CHUNK = 256
"""Neurons sorted at once on the GPU. 512 ran short of memory on an L4."""


class StopForward(Exception):
    """The hook has captured the activations. The layers above are not needed."""


def writer_activations(model: PreTrainedModel, batch: Batch, layer: int, writer: Writer) -> Activations:
    captured: list[Activations] = []

    def capture_and_stop(_module, args) -> None:
        captured.append(args[0].detach())
        raise StopForward

    with hooks([writer_projection(model, layer, writer).register_forward_pre_hook(capture_and_stop)]):
        try:
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        except StopForward:
            return captured[0]
    raise RuntimeError(f"{writer} projection did not run at layer {layer}")


@torch.no_grad()
def layer_activations(
    model: PreTrainedModel, windows: list[list[int]], layer: int, writer: Writer, pad_id: int, batch_size: int
) -> Float[Tensor, "token neuron"]:
    """Every neuron of one layer at every real token, in float16 on the CPU."""
    rows = []
    for batch in batches(windows, pad_id, batch_size, model.device):
        values = writer_activations(model, batch, layer, writer)
        rows.append(values[batch.attention_mask.bool()].half().cpu())
    return torch.cat(rows)


def quantiles_per_neuron(
    activations: Float[Tensor, "token neuron"], quantiles: list[float], device: str | torch.device = "cpu"
) -> Float[Tensor, "quantile neuron"]:
    """The k-th smallest value per neuron, with k = int(quantile * tokens). Sorts a chunk of neurons at a time."""
    tokens, neurons = activations.shape
    ranks = torch.tensor([max(1, int(quantile * tokens)) - 1 for quantile in quantiles], device=device)
    out = torch.empty(len(quantiles), neurons)
    for start in range(0, neurons, NEURON_CHUNK):
        chunk = activations[:, start : start + NEURON_CHUNK].to(device).float()
        out[:, start : start + NEURON_CHUNK] = chunk.sort(0).values[ranks].cpu()
    return out
