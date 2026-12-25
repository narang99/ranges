"""Hard activation-band ablation and next-token metrics."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from safetensors import safe_open
from torch import Tensor
from transformers import PreTrainedModel

from .batching import batches
from .config import EvaluationConfig, Writer
from .models import ModelAdapter, hooks

Neurons = Float[Tensor, "batch seq neuron"]
NeuronMask = Bool[Tensor, "batch seq neuron"]
PairBounds = Float[Tensor, "pair layer neuron"]


class Poles(NamedTuple):
    layers: list[int]
    low: Float[Tensor, "layer neuron"]
    high: Float[Tensor, "layer neuron"]
    replacement: Float[Tensor, "layer neuron"]
    writer: Writer = "mlp"
    pairs_low: PairBounds | None = None
    pairs_high: PairBounds | None = None
    """Bounded keep ranges inside the band, from a multi-interval training run. None: a plain two-tail band."""

    def row(self, layer: int) -> int:
        if layer not in self.layers:
            raise ValueError(f"No poles for layer {layer}; the thresholds file has {self.layers}")
        return self.layers.index(layer)


def load_poles(path: Path, low: str, high: str, device: str | torch.device, replacement: str, writer: Writer = "mlp") -> Poles:
    with safe_open(path, framework="pt", device=str(device)) as file:
        stored_writer = (file.metadata() or {}).get("writer", "mlp")
        if stored_writer != writer:
            raise ValueError(f"{path} contains {stored_writer} thresholds, but the run selects {writer}")
        layers = file.get_tensor("layers").tolist()
        has_pairs = "pair_lo" in file.keys()
        pairs_low = file.get_tensor("pair_lo") if has_pairs else None
        pairs_high = file.get_tensor("pair_hi") if has_pairs else None
        return Poles(
            layers, file.get_tensor(low), file.get_tensor(high), file.get_tensor(replacement), writer, pairs_low, pairs_high
        )


def band_mask(a: Neurons, low: Float[Tensor, " neuron"], high: Float[Tensor, " neuron"]) -> NeuronMask:
    return (a > low) & (a < high)


def pair_mask(a: Neurons, pair_low: Float[Tensor, " neuron"], pair_high: Float[Tensor, " neuron"]) -> NeuronMask:
    """Strictly inside one bounded pair. A pair with `pair_low >= pair_high` keeps nothing."""
    return (a > pair_low) & (a < pair_high)


def replaced_mask(
    a: Neurons,
    low: Float[Tensor, " neuron"],
    high: Float[Tensor, " neuron"],
    pairs_low: Float[Tensor, "pair neuron"] | None = None,
    pairs_high: Float[Tensor, "pair neuron"] | None = None,
) -> NeuronMask:
    """Inside the band and outside every pair: the cells set to the replacement.

    Training (`learned_bands.MultiBandGate`) and evaluation both call this, so a saved gate scores what was trained.
    """
    replaced = band_mask(a, low, high)
    if pairs_low is not None and pairs_high is not None:
        for pair_low, pair_high in zip(pairs_low, pairs_high):
            replaced &= ~pair_mask(a, pair_low, pair_high)
    return replaced


class MeanAblation:
    """The hooks of one ablation, and the share of cells they ablated at real tokens."""

    def __init__(self, poles: Poles, layers: list[int]):
        self.poles = poles
        self.layers = layers
        self.rows = {layer: poles.row(layer) for layer in layers}
        self.tokens: Bool[Tensor, "batch seq"] | None = None
        self.ablated = {layer: 0 for layer in layers}
        self.cells = {layer: 0 for layer in layers}

    def replace(self, layer: int):
        row = self.rows[layer]
        low, high, replacement = self.poles.low[row], self.poles.high[row], self.poles.replacement[row]
        pairs_low = None if self.poles.pairs_low is None else self.poles.pairs_low[:, row]
        pairs_high = None if self.poles.pairs_high is None else self.poles.pairs_high[:, row]

        def hook(_module, args):
            a = args[0]
            mask = replaced_mask(a, low, high, pairs_low, pairs_high)
            self.count(layer, mask)
            return (torch.where(mask, replacement.to(a.dtype), a),)

        return hook

    def count(self, layer: int, mask: NeuronMask) -> None:
        if self.tokens is None:
            return
        self.ablated[layer] += (mask & self.tokens[..., None]).sum()
        self.cells[layer] += self.tokens.sum() * mask.shape[-1]

    def ablated_fraction(self) -> dict[int, float]:
        return {layer: float(self.ablated[layer] / self.cells[layer]) for layer in self.layers}

    @contextmanager
    def applied(self, model: PreTrainedModel, adapter: ModelAdapter) -> Iterator[None]:
        handles = [
            adapter.writer_projection(model, layer, self.poles.writer).register_forward_pre_hook(self.replace(layer))
            for layer in self.layers
        ]
        with hooks(handles):
            yield


class ReadBatch(NamedTuple):
    input_ids: Int[Tensor, "batch seq"]
    attention_mask: Int[Tensor, "batch seq"]
    read: Bool[Tensor, "batch seq"]
    """Positions whose next-token distribution counts."""


class Totals(BaseModel):
    positions: int = 0
    loss_intact: float = 0.0
    loss_ablated: float = 0.0
    kl: float = 0.0


def text_batches(
    windows: list[list[int]], pad_id: int, batch_size: int, skip_first: int, device: str | torch.device
) -> Iterator[ReadBatch]:
    """Every position from `skip_first` on that has a real next token."""
    for batch in batches(windows, pad_id, batch_size, device):
        read = torch.zeros_like(batch.attention_mask, dtype=torch.bool)
        read[:, :-1] = batch.attention_mask[:, 1:].bool()
        read[:, :skip_first] = False
        if read.any():
            yield ReadBatch(batch.input_ids, batch.attention_mask, read)


def next_token_log_probs(model: PreTrainedModel, batch: ReadBatch) -> Float[Tensor, "position vocab"]:
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    return logits[batch.read].float().log_softmax(-1)


def summed_loss(log_probs: Float[Tensor, "position vocab"], targets: Int[Tensor, " position"]) -> float:
    return float(-log_probs.gather(-1, targets[:, None]).sum())


def position_kl(intact: Float[Tensor, "position vocab"], ablated: Float[Tensor, "position vocab"]) -> Float[Tensor, " position"]:
    """KL(intact || ablated) at each position."""
    return F.kl_div(ablated, intact, log_target=True, reduction="none").sum(-1)


def summed_kl(intact: Float[Tensor, "position vocab"], ablated: Float[Tensor, "position vocab"]) -> float:
    """KL(intact || ablated), summed over positions."""
    return float(F.kl_div(ablated, intact, log_target=True, reduction="sum"))


@torch.no_grad()
def compare(
    model: PreTrainedModel, adapter: ModelAdapter, batches: Iterator[ReadBatch], ablations: list[MeanAblation]
) -> list[Totals]:
    """Reuse each batch's intact predictions for every ablation arm."""
    totals = [Totals() for _ in ablations]
    for batch in batches:
        intact = next_token_log_probs(model, batch)
        targets = batch.input_ids.roll(-1, dims=1)[batch.read]
        loss_intact = summed_loss(intact, targets)
        for ablation, total in zip(ablations, totals):
            ablation.tokens = batch.attention_mask.bool()
            try:
                with ablation.applied(model, adapter):
                    ablated = next_token_log_probs(model, batch)
            finally:
                ablation.tokens = None
            total.positions += len(targets)
            total.loss_intact += loss_intact
            total.loss_ablated += summed_loss(ablated, targets)
            total.kl += summed_kl(intact, ablated)
            del ablated
    return totals


class AblationResult(BaseModel):
    name: str
    layers: list[int]
    ablated_fraction: float
    """Share of (token, neuron) cells ablated over the ablated layers, at real text tokens."""
    ablated_fraction_per_layer: dict[int, float]
    active_share: float
    positions: int
    loss_intact: float
    loss_ablated: float
    loss_change: float
    kl_total: float
    kl_per_position: float


def ablation_result(name: str, ablation: MeanAblation, fractions: dict[int, float], text: Totals) -> AblationResult:
    ablated = sum(fractions.values()) / len(fractions)
    return AblationResult(
        name=name,
        layers=ablation.layers,
        ablated_fraction=ablated,
        active_share=1 - ablated,
        ablated_fraction_per_layer=fractions,
        positions=text.positions,
        loss_intact=text.loss_intact / text.positions,
        loss_ablated=text.loss_ablated / text.positions,
        loss_change=(text.loss_ablated - text.loss_intact) / text.positions,
        kl_total=text.kl,
        kl_per_position=text.kl / text.positions,
    )


def configured_ablations(cfg: EvaluationConfig, model: PreTrainedModel) -> dict[str, MeanAblation]:
    from .topk import load_top_k  # topk builds on this module

    layers = cfg.layers.layers(model.config.num_hidden_layers)
    arms = {
        arm.name: MeanAblation(load_poles(arm.thresholds, arm.low, arm.high, model.device, arm.replacement, cfg.writer), layers)
        for arm in cfg.bands
    }
    return arms | {arm.name: load_top_k(arm, model, layers, cfg.writer) for arm in cfg.top_k}
