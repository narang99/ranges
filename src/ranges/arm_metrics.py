"""How far each arm is from the intact model on one set of texts: share kept, FVU of the MLP outputs, and KL."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import MeanAblation, ReadBatch, next_token_log_probs, summed_kl
from .models import ModelAdapter
from .topk import captured_mlps


class ArmMetrics(BaseModel):
    """- FVU: squared error of a layer's MLP output over its variance, a mean over layers. The first token of each text is
      left out, because its norm is an outlier.
    - Local FVU: every layer reads the intact model's input, as the attribution graphs do.
    - In-context FVU: all layers are gated at once, so errors add up.
    """

    kept: float
    kl: float
    local_fvu: float
    in_context_fvu: float
    tokens: int


def squared(values: Float[Tensor, "token d_model"]) -> float:
    return float(values.float().pow(2).sum())


@torch.no_grad()
def arm_metrics(
    model: PreTrainedModel, adapter: ModelAdapter, arms: dict[str, MeanAblation], batches: Iterable[ReadBatch]
) -> dict[str, ArmMetrics]:
    """KL at the `read` positions of each batch. Share kept over all real tokens."""
    batches = list(batches)
    layers = list(range(model.config.num_hidden_layers))
    count = 0
    total = torch.zeros(len(layers), model.config.hidden_size, dtype=torch.float64)
    square = torch.zeros(len(layers), dtype=torch.float64)
    local = {name: torch.zeros(len(layers), dtype=torch.float64) for name in arms}
    in_context = {name: torch.zeros(len(layers), dtype=torch.float64) for name in arms}
    kl, positions = dict.fromkeys(arms, 0.0), 0
    for arm in arms.values():
        arm.ablated, arm.cells = dict.fromkeys(layers, 0), dict.fromkeys(layers, 0)
    for batch in batches:
        real = batch.attention_mask.bool()
        after_first = real & (real.cumsum(1) > 1)
        with captured_mlps(model, adapter, layers) as seen:
            intact = next_token_log_probs(model, batch)
        intact_mlps = {layer: (values, output[after_first]) for layer, (values, output) in seen.items()}
        count += int(after_first.sum())
        positions += len(intact)
        for layer, (_, output) in intact_mlps.items():
            total[layer] += output.cpu().double().sum(0)
            square[layer] += squared(output)
        for name, arm in arms.items():
            for layer, (values, output) in intact_mlps.items():
                local[name][layer] += squared(gated_output(model, adapter, arm, layer, values)[after_first] - output)
            arm.tokens = real
            try:
                with arm.applied(model, adapter), captured_mlps(model, adapter, layers) as gated:
                    kl[name] += summed_kl(intact, next_token_log_probs(model, batch))
            finally:
                arm.tokens = None
            for layer, (_, output) in gated.items():
                in_context[name][layer] += squared(output[after_first] - intact_mlps[layer][1])
    variance = square - total.pow(2).sum(1) / count
    return {
        name: ArmMetrics(
            kept=1 - sum(arm.ablated_fraction().values()) / len(layers),
            kl=kl[name] / positions,
            local_fvu=float((local[name] / variance).mean()),
            in_context_fvu=float((in_context[name] / variance).mean()),
            tokens=positions,
        )
        for name, arm in arms.items()
    }


def gated_output(
    model: PreTrainedModel, adapter: ModelAdapter, arm: MeanAblation, layer: int, values: Float[Tensor, "batch seq neuron"]
) -> Float[Tensor, "batch seq d_model"]:
    """One gated MLP on intact values."""
    (gated,) = arm.replace(layer)(None, (values,))
    output = F.linear(gated, adapter.writer_projection(model, layer, arm.poles.writer).weight)
    maps = getattr(arm, "maps", None)
    return output if maps is None else maps.apply_to(output, arm.rows[layer])
