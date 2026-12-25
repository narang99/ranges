"""Top-k MLP neurons per token, optionally followed by a trained output map: the "sparsified MLP" of arXiv 2610.24521.

Selection: per layer and token, the `k` units with the largest |a| stay, with `a` the input of the MLP down-projection.
- That is where the band gates act too, so an arm that keeps k of 3,072 units has a kept share of exactly k / 3072.
- Dropped units become 0, as in the paper, or their calibration median, as in the band gates.

Output map (`recon` in the paper): the MLP output `y` becomes `y W + b`, with one `W` and `b` per layer.
- It replaces the down-projection with a trained one of the same shape. The band gates train no weights.
- Loss per batch: FVU + (FVU / KL).detach() * KL.
  - FVU: per layer, squared error over the variance of the intact MLP output, on the intact model's activations; mean
    over layers. The layers do not interact in this term.
  - KL: KL(intact || model with every MLP replaced) per read position.
  - The ratio makes both terms the same size in every batch. The paper only says "scaled to match the FVU loss". This
    form is OpenAudit's (`train_neuron_correction.py`), after arXiv 2503.17272.
- `W` starts at the identity and `b` at 0: the untrained top-k model.
- Muon for the matrices and Adam for the biases, as in the paper.
"""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import PreTrainedModel

from .ablation import MeanAblation, NeuronMask, Neurons, Poles, ReadBatch, next_token_log_probs
from .config import TopKArm, TopKTraining, Writer
from .learned_bands import scheduled_lr_factor
from .models import ModelAdapter, hooks

Residual = Float[Tensor, "*token d_model"]


def dropped_mask(a: Neurons, k: int) -> NeuronMask:
    """True for every unit outside the token's `k` largest |a|. Exactly `k` units stay, also under ties."""
    dropped = torch.ones_like(a, dtype=torch.bool)
    return dropped.scatter_(-1, a.detach().abs().topk(k, dim=-1).indices, False)


class OutputMaps(nn.Module):
    """One linear map `y W + b` per layer, on the output of the down-projection. Starts at the identity."""

    def __init__(self, n_layers: int, d_model: int):
        super().__init__()
        self.weight = nn.ParameterList([nn.Parameter(torch.eye(d_model)) for _ in range(n_layers)])
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(n_layers)])

    def apply_to(self, y: Residual, row: int) -> Residual:
        return y @ self.weight[row].to(y.dtype) + self.bias[row].to(y.dtype)

    def save(self, path: Path, metadata: dict[str, str]) -> None:
        tensors = {"weight": torch.stack(list(self.weight)), "bias": torch.stack(list(self.bias))}
        save_file({name: t.detach().float().cpu().contiguous() for name, t in tensors.items()}, str(path), metadata=metadata)

    @classmethod
    def load(cls, path: Path) -> "OutputMaps":
        tensors = load_file(str(path))
        maps = cls(*tensors["bias"].shape)
        with torch.no_grad():
            for row in range(len(maps.weight)):
                maps.weight[row].copy_(tensors["weight"][row])
                maps.bias[row].copy_(tensors["bias"][row])
        return maps


class TopKAblation(MeanAblation):
    """The hooks of one top-k arm. Counts kept cells like the band arms do."""

    def __init__(self, k: int, layers: list[int], replacement: Float[Tensor, "layer neuron"], writer: Writer = "mlp",
                 maps: OutputMaps | None = None):
        unused = torch.zeros_like(replacement)
        super().__init__(Poles(layers, unused, unused, replacement, writer), layers)
        self.k = k
        self.maps = maps

    def replace(self, layer: int):
        replacement = self.poles.replacement[self.rows[layer]]

        def hook(_module, args):
            a = args[0]
            mask = dropped_mask(a, self.k)
            self.count(layer, mask)
            return (torch.where(mask, replacement.to(a.dtype), a),)

        return hook

    @contextmanager
    def applied(self, model: PreTrainedModel, adapter: ModelAdapter) -> Iterator[None]:
        maps = self.maps
        if maps is None:
            handles = []
        else:
            handles = [
                adapter.writer_projection(model, layer, self.poles.writer).register_forward_hook(
                    lambda _module, _args, y, row=self.rows[layer]: maps.apply_to(y, row)
                )
                for layer in self.layers
            ]
        with hooks(handles), super().applied(model, adapter):
            yield


def dropped_fill(medians: Path | None, model: PreTrainedModel, layers: list[int]) -> Float[Tensor, "layer neuron"]:
    """The value of each dropped unit: its median from a poles file, or 0 without one."""
    if medians is None:
        return torch.zeros(len(layers), model.config.intermediate_size, device=model.device)
    saved = load_file(str(medians), device=str(model.device))
    rows = [saved["layers"].tolist().index(layer) for layer in layers]
    return saved["p50"][rows].float()


def load_top_k(arm: TopKArm, model: PreTrainedModel, layers: list[int], writer: Writer) -> TopKAblation:
    replacement = dropped_fill(arm.medians, model, layers)
    maps = None
    if arm.correction is not None:
        maps = OutputMaps.load(arm.correction).to(model.device).requires_grad_(False)
        if len(maps.weight) != len(layers) or layers[0] != 0:
            raise ValueError(f"{arm.correction} has {len(maps.weight)} layers, but the run gates layers {layers}")
    return TopKAblation(arm.k, layers, replacement, writer, maps)


@contextmanager
def captured_mlps(model: PreTrainedModel, adapter: ModelAdapter, layers: list[int]) -> Iterator[dict[int, tuple[Tensor, Tensor]]]:
    """Per layer: the down-projection's input and output of the forward pass run inside the context."""
    seen: dict[int, tuple[Tensor, Tensor]] = {}

    def keep(layer: int):
        def hook(_module, args, y):
            seen[layer] = (args[0], y)

        return hook

    with hooks([adapter.writer_projection(model, layer, "mlp").register_forward_hook(keep(layer)) for layer in layers]):
        yield seen


def unexplained_variance(out: Float[Tensor, "token d_model"], target: Float[Tensor, "token d_model"]) -> Float[Tensor, ""]:
    """FVU: squared error over the target's variance around its token mean."""
    target = target.float()
    return (out.float() - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()


class CorrectionStep(BaseModel):
    step: int
    tokens: int
    fvu: float
    kl: float
    lr: float


def backward_batch(model: PreTrainedModel, adapter: ModelAdapter, ablation: TopKAblation, batch: ReadBatch, scale: float,
                   autocast: bool) -> tuple[float, float]:
    """Accumulate `scale` times the gradient of the loss of one batch. Returns (FVU, KL)."""
    maps = ablation.maps
    context = torch.autocast(model.device.type, dtype=torch.bfloat16) if autocast else nullcontext()
    real = batch.attention_mask.bool()
    fvu = 0.0
    with context:
        with torch.no_grad(), captured_mlps(model, adapter, ablation.layers) as seen:
            intact = next_token_log_probs(model, batch)
        for layer in ablation.layers:
            a, target = (t[real] for t in seen.pop(layer))
            row = ablation.rows[layer]
            with torch.no_grad():
                kept = torch.where(dropped_mask(a, ablation.k), ablation.poles.replacement[row].to(a.dtype), a)
                y = F.linear(kept, adapter.writer_projection(model, layer, "mlp").weight)
            layer_fvu = unexplained_variance(maps.apply_to(y, row), target) / len(ablation.layers)
            (scale * layer_fvu).backward()
            fvu += float(layer_fvu)
        with ablation.applied(model, adapter):
            replaced = next_token_log_probs(model, batch)
        kl = F.kl_div(replaced, intact, log_target=True, reduction="sum") / len(intact)
    (scale * fvu / max(float(kl), 1e-6) * kl).backward()
    return fvu, float(kl)


@torch.no_grad()
def validation_kl(model: PreTrainedModel, adapter: ModelAdapter, ablation: TopKAblation, batches: list[ReadBatch]) -> float:
    total, positions = 0.0, 0
    for batch in batches:
        intact = next_token_log_probs(model, batch)
        with ablation.applied(model, adapter):
            replaced = next_token_log_probs(model, batch)
        total += float(F.kl_div(replaced, intact, log_target=True, reduction="sum"))
        positions += len(intact)
    return total / positions


def train_output_maps(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    ablation: TopKAblation,
    batches: list[ReadBatch],
    validation: list[ReadBatch],
    cfg: TopKTraining,
    on_best: Callable[[int, float], None],
) -> tuple[list[CorrectionStep], dict[int, float]]:
    """One pass over `batches`: linear warmup, then cosine decay to 0. Returns the steps and the validation KLs.

    `on_best(step, kl)` runs whenever the validation KL is the lowest so far, step 0 included.
    """
    model.requires_grad_(False)
    maps = ablation.maps
    optimizers = [
        torch.optim.Muon(list(maps.weight), lr=cfg.lr, weight_decay=0.0),
        torch.optim.Adam(list(maps.bias), lr=cfg.lr),
    ]
    groups = [batches[i : i + cfg.batches_per_step] for i in range(0, len(batches), cfg.batches_per_step)][: cfg.max_steps]
    steps: list[CorrectionStep] = []
    validated: dict[int, float] = {}
    tokens = 0
    for step in range(len(groups) + 1):
        if step % cfg.validate_every == 0 or step == len(groups):
            validated[step] = validation_kl(model, adapter, ablation, validation)
            print(f"[validation] step {step}: kl {validated[step]:.4f}", flush=True)
            if validated[step] == min(validated.values()):
                on_best(step, validated[step])
        if step == len(groups):
            break
        lr = cfg.lr * scheduled_lr_factor("cosine", step, len(groups), cfg.warmup_steps)
        for optimizer in optimizers:
            optimizer.zero_grad()
            optimizer.param_groups[0]["lr"] = lr
        group = groups[step]
        losses = [backward_batch(model, adapter, ablation, batch, 1 / len(group), cfg.autocast) for batch in group]
        fvu, kl = (sum(values) / len(group) for values in zip(*losses))
        if not math.isfinite(fvu + kl):
            raise ValueError(f"The loss is not finite at step {step}: fvu {fvu}, kl {kl}")
        for optimizer in optimizers:
            optimizer.step()
        tokens += sum(int(batch.attention_mask.sum()) for batch in group)
        steps.append(CorrectionStep(step=step, tokens=tokens, fvu=fvu, kl=kl, lr=lr))
        if step % 10 == 0:
            print(f"[train] step {step}/{len(groups)}: fvu {fvu:.4f}, kl {kl:.4f}, lr {lr:.3g}, tokens {tokens}", flush=True)
    return steps, validated
