"""Ablation arms: which activation values are replaced, and the hooks that replace them.

An arm only decides the mask of replaced cells. Everything else is shared, so all arms are counted the same way. A cell
is one neuron at one token.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import TokenMask
from .config import BandArm, EvaluationConfig, TopKArm, Writer
from .model import Activations, Residual, rewritten_activations, rewritten_outputs, writer_projection
from .output_map import OutputMaps
from .thresholds import Bands, PerLayerNeuron, load_bands, load_poles

CellMask = Bool[Tensor, "batch seq neuron"]
RowMask = Bool[Tensor, " batch"]
PerNeuron = Float[Tensor, " neuron"]


class KeptCount:
    """Counts the kept cells of one forward pass at real tokens. The sums carry a gradient if the masks do."""

    def __init__(self, tokens: TokenMask):
        self.tokens = tokens
        self.kept: dict[int, Float[Tensor, ""]] = {}
        self.cells: dict[int, int] = {}

    def add(self, layer: int, kept: CellMask | Activations) -> None:
        self.kept[layer] = (kept * self.tokens[..., None]).sum()
        self.cells[layer] = int(self.tokens.sum()) * kept.shape[-1]

    def total_kept(self) -> Float[Tensor, ""]:
        return sum(self.kept.values())


def inside_band(values: Activations, low: PerNeuron, high: PerNeuron) -> CellMask:
    """The cells a band replaces. Training and evaluation both call this, so a saved gate scores what was trained."""
    return (values > low) & (values < high)


def outside_top_k(values: Activations, k: int) -> CellMask:
    """True for every unit outside the token's `k` largest absolute values. Exactly `k` stay, also under ties."""
    dropped = torch.ones_like(values, dtype=torch.bool)
    return dropped.scatter_(-1, values.detach().abs().topk(k, dim=-1).indices, False)


class Ablation(ABC):
    """One arm: the cells of `replaced_cells` are set to `replacement`."""

    def __init__(self, layers: list[int], replacement: PerLayerNeuron, writer: Writer):
        self.layers = layers
        self.replacement = replacement
        self.writer = writer

    @abstractmethod
    def replaced_cells(self, values: Activations, row: int) -> CellMask:
        """`row` is the position of the layer in `layers`."""

    @contextmanager
    def applied(self, model: PreTrainedModel, count: KeptCount | None = None, rows: RowMask | None = None) -> Iterator[None]:
        """With `rows`, only those rows of the batch are ablated (`ranges.attention_swap`)."""

        def rewrite(values: Activations, row: int) -> Activations:
            replaced = self.replaced_cells(values, row)
            if rows is not None:
                replaced = replaced & rows[:, None, None]
            if count is not None:
                count.add(self.layers[row], ~replaced)
            return torch.where(replaced, self.replacement[row].to(values.dtype), values)

        with rewritten_activations(model, self.writer, self.layers, rewrite):
            yield


class BandAblation(Ablation):
    def __init__(self, bands: Bands):
        super().__init__(bands.layers, bands.replacement, bands.writer)
        self.bands = bands

    def replaced_cells(self, values: Activations, row: int) -> CellMask:
        return inside_band(values, self.bands.low[row], self.bands.high[row])


class TopKAblation(Ablation):
    """With an `output_map`, the writer's output also goes through that layer's trained map (`ranges.output_map`)."""

    def __init__(
        self,
        k: int,
        layers: list[int],
        replacement: PerLayerNeuron,
        writer: Writer,
        output_map: OutputMaps | None = None,
    ):
        super().__init__(layers, replacement, writer)
        self.k = k
        self.output_map = output_map
        if output_map is not None and output_map.layers != layers:
            raise ValueError(f"The output map covers layers {output_map.layers}, but the arm gates {layers}")

    def replaced_cells(self, values: Activations, row: int) -> CellMask:
        return outside_top_k(values, self.k)

    @contextmanager
    def applied(self, model: PreTrainedModel, count: KeptCount | None = None, rows: RowMask | None = None) -> Iterator[None]:
        def mapped(output: Residual, row: int) -> Residual:
            changed = self.output_map.apply_to(output, row)
            return changed if rows is None else torch.where(rows[:, None, None], changed, output)

        with ExitStack() as stack:
            stack.enter_context(super().applied(model, count, rows))
            if self.output_map is not None:
                stack.enter_context(rewritten_outputs(model, self.writer, self.layers, mapped))
            yield


def band_arm(arm: BandArm, model: PreTrainedModel, layers: list[int], writer: Writer) -> BandAblation:
    bands = load_bands(arm.thresholds, writer, model.device, arm.low, arm.high, arm.replacement)
    return BandAblation(bands.select(layers))


def zero_fill(model: PreTrainedModel, layers: list[int], writer: Writer) -> PerLayerNeuron:
    units = writer_projection(model, layers[0], writer).in_features
    return torch.zeros(len(layers), units, device=model.device)


def top_k_arm(arm: TopKArm, model: PreTrainedModel, layers: list[int], writer: Writer) -> TopKAblation:
    if arm.medians is not None:
        fill = load_poles(arm.medians, writer, model.device).select(layers).replacement
    else:
        fill = zero_fill(model, layers, writer)
    output_map = OutputMaps.load(arm.output_map, model.device) if arm.output_map is not None else None
    return TopKAblation(arm.k, layers, fill, writer, output_map)


def snapshot_arms(folder: Path) -> list[BandArm]:
    """One arm per saved epoch of a training run, in epoch order."""
    epochs = {int(re.search(r"epoch(\d+)", path.name)[1]): path for path in folder.glob("thresholds_epoch*.safetensors")}
    if not epochs:
        raise FileNotFoundError(f"No thresholds_epoch*.safetensors in {folder}")
    return [BandArm(name=f"epoch {epoch}", thresholds=epochs[epoch]) for epoch in sorted(epochs)]


def configured_arms(cfg: EvaluationConfig, model: PreTrainedModel) -> dict[str, Ablation]:
    """Arm name to ablation, for every arm of the config."""
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    bands = cfg.bands + (snapshot_arms(cfg.snapshots_of) if cfg.snapshots_of is not None else [])
    arms = {arm.name: band_arm(arm, model, layers, cfg.writer) for arm in bands}
    return arms | {arm.name: top_k_arm(arm, model, layers, cfg.writer) for arm in cfg.top_k}
