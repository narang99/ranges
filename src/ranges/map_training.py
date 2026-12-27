"""Training of the trained output map (`ranges.output_map`): FVU plus KL, Muon on the matrices.

Loss per batch: FVU + (FVU / KL).detach() * KL.
- FVU: per layer, the squared error of the mapped top-k output against the intact MLP output, over the variance of the
  intact output. It is computed on the intact model's activations, so the layers do not interact. Mean over layers.
- KL: KL(intact || model with every layer replaced) per read position.
- The ratio makes both terms the same size in every batch. The paper only says "scaled to match the FVU loss". This form
  follows OpenAudit's `train_neuron_correction.py`, after arXiv 2503.17272.

Muon for the matrices and Adam for the biases, as in the paper. One pass over the text with a cosine learning rate.
"""

import math
from collections.abc import Callable
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import TopKAblation, outside_top_k
from .batching import ReadBatch
from .config import OutputMapTraining
from .metrics import next_token_log_probs, summed_kl
from .model import captured_writers, writer_projection
from .training import lr_factor

TokenResidual = Float[Tensor, "token d_model"]


def unexplained_variance(output: TokenResidual, target: TokenResidual) -> Float[Tensor, ""]:
    """FVU: squared error over the target's variance around its mean over tokens."""
    target = target.float()
    return (output.float() - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()


class MapStep(BaseModel):
    step: int
    tokens: int
    fvu: float
    kl: float
    lr: float


def backward_batch(
    model: PreTrainedModel, ablation: TopKAblation, batch: ReadBatch, scale: float, autocast: bool
) -> tuple[float, float]:
    """Accumulate `scale` times the gradient of one batch's loss. Returns (mean FVU, KL) of the batch.

    - The FVU term is backpropagated layer by layer. One layer's graph is freed before the next is built, so memory does
      not grow with the number of layers.
    - The forward passes run under bfloat16 autocast if asked. The KL backward runs outside it, as in the original code.
    """
    context = torch.autocast(model.device.type, dtype=torch.bfloat16) if autocast else nullcontext()
    maps = ablation.output_map
    real = batch.real_tokens()
    fvu = 0.0
    with context:
        with torch.no_grad(), captured_writers(model, ablation.writer, ablation.layers) as seen:
            intact = next_token_log_probs(model, batch)
        for row, layer in enumerate(ablation.layers):
            activations, target = (tensor[real] for tensor in seen.pop(layer))
            with torch.no_grad():
                kept = torch.where(outside_top_k(activations, ablation.k), 0.0, activations)
                top_k_output = F.linear(kept, writer_projection(model, layer, ablation.writer).weight)
            layer_fvu = unexplained_variance(maps.apply_to(top_k_output, row), target) / len(ablation.layers)
            (scale * layer_fvu).backward()
            fvu += layer_fvu.detach().item()
        with ablation.applied(model):
            replaced = next_token_log_probs(model, batch)
        kl = summed_kl(intact, replaced) / len(intact)
    (scale * fvu / max(float(kl), 1e-6) * kl).backward()
    return fvu, float(kl)


@torch.no_grad()
def validation_kl(model: PreTrainedModel, ablation: TopKAblation, batches: list[ReadBatch]) -> float:
    total, positions = 0.0, 0
    for batch in batches:
        intact = next_token_log_probs(model, batch)
        with ablation.applied(model):
            total += float(summed_kl(intact, next_token_log_probs(model, batch)))
        positions += len(intact)
    return total / positions


def train_output_maps(
    model: PreTrainedModel,
    ablation: TopKAblation,
    batches: list[ReadBatch],
    validation: list[ReadBatch],
    cfg: OutputMapTraining,
    on_best: Callable[[int, float], None],
) -> tuple[list[MapStep], dict[int, float]]:
    """One pass over `batches`. Returns the steps and the validation KL at each validated step.

    `on_best(step, kl)` runs whenever the validation KL is the lowest so far, step 0 included, so the saved map is the
    best validated one.
    """
    model.requires_grad_(False)
    maps = ablation.output_map
    maps.requires_grad_(True)
    optimizers = [
        torch.optim.Muon(list(maps.weight), lr=cfg.lr, weight_decay=0.0),
        torch.optim.Adam(list(maps.bias), lr=cfg.lr),
    ]
    groups = [batches[i : i + cfg.batches_per_step] for i in range(0, len(batches), cfg.batches_per_step)][: cfg.max_steps]
    steps: list[MapStep] = []
    validated: dict[int, float] = {}
    tokens = 0
    for step in range(len(groups) + 1):
        if step % cfg.validate_every == 0 or step == len(groups):
            validated[step] = validation_kl(model, ablation, validation)
            print(f"[validation] step {step}: kl {validated[step]:.4f}", flush=True)
            if validated[step] == min(validated.values()):
                on_best(step, validated[step])
        if step == len(groups):
            break
        lr = cfg.lr * lr_factor(step, len(groups), cfg.warmup_steps)
        for optimizer in optimizers:
            optimizer.zero_grad()
            optimizer.param_groups[0]["lr"] = lr
        group = groups[step]
        losses = [backward_batch(model, ablation, batch, 1 / len(group), cfg.autocast) for batch in group]
        fvu, kl = (sum(values) / len(group) for values in zip(*losses))
        if not math.isfinite(fvu + kl):
            raise ValueError(f"The loss is not finite at step {step}: fvu {fvu}, kl {kl}")
        for optimizer in optimizers:
            optimizer.step()
        tokens += sum(int(batch.attention_mask.sum()) for batch in group)
        steps.append(MapStep(step=step, tokens=tokens, fvu=fvu, kl=kl, lr=lr))
        if step % 10 == 0:
            print(f"[train] step {step}/{len(groups)}: fvu {fvu:.4f}, kl {kl:.4f}, lr {lr:.3g}, tokens {tokens}", flush=True)
    maps.requires_grad_(False)
    return steps, validated
