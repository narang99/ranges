"""The trainable gate: two thresholds per neuron, learned through a hard band test.

Forward: values strictly between `lo` and `hi` become the neuron's calibration median. This is the test of
`ablation.inside_band`, so a trained gate scores the same in evaluation.

Backward: the band test is a step and has no gradient. The thresholds get the JumpReLU straight-through estimate.
- With `kept = 1 - H(a - lo) * H(hi - a)` and `out = median + (a - median) * kept`:
  - `d kept / d lo = +K((a - lo) / w) / w` where `a < hi`;
  - `d kept / d hi = -K((a - hi) / w) / w` where `a > lo`.
- `K` is a rectangle of width 1, and `w` is the kernel width. A threshold only hears values within `w / 2` of it.
- The value `a` gets the gradient of the hard gate.

Units: thresholds move in widths, where one width is the neuron's p95 - p5. So one learning rate and one kernel width
fit every neuron's scale.

Open start: both thresholds start at the median, so every value is kept and training starts from the intact model. The
replaced band grows outwards from there. A closed start is not supported: its thresholds barely move, because few
values lie close to them.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from einops import reduce
from pydantic import BaseModel
from torch import nn
from transformers import PreTrainedModel

from .ablation import KeptCount, PerNeuron, inside_band
from .model import Activations, rewritten_activations
from .thresholds import Bands, PerLayerNeuron, save_thresholds

MIN_WIDTH = 1e-6
"""A neuron with a constant value has a width of 0, and the kernel divides by the width."""

SUMMARY_QUANTILES = {"p1": 0.01, "p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99}


class BandGate(torch.autograd.Function):
    """(`out`, `kept`): the ablated values, and 1.0 where the value stays."""

    @staticmethod
    def forward(ctx, values: Activations, low: PerNeuron, high: PerNeuron, median: PerNeuron, kernel_width: PerNeuron):
        replaced = inside_band(values, low, high)
        ctx.save_for_backward(values, low, high, median, kernel_width)
        return torch.where(replaced, median.to(values.dtype), values), (~replaced).float()

    @staticmethod
    def backward(ctx, grad_out: Activations, grad_kept: Activations):
        values, low, high, median, kernel_width = ctx.saved_tensors
        kept = ~inside_band(values, low, high)
        value = values.float()
        grad_gate = grad_out.float() * (value - median) + grad_kept
        near_low = ((value - low).abs() < kernel_width / 2) & (value < high)
        near_high = ((value - high).abs() < kernel_width / 2) & (value > low)
        grad_low = reduce(grad_gate * near_low, "batch seq neuron -> neuron", "sum") / kernel_width
        grad_high = -reduce(grad_gate * near_high, "batch seq neuron -> neuron", "sum") / kernel_width
        return grad_out * kept, grad_low, grad_high, None, None


class LayerSummary(BaseModel):
    """Where one layer's thresholds ended, in widths from the median."""

    layer: int
    fully_kept_neurons: int
    low_offset_quantiles: dict[str, float]
    high_offset_quantiles: dict[str, float]


def offset_quantiles(offsets: PerNeuron) -> dict[str, float]:
    levels = torch.tensor(list(SUMMARY_QUANTILES.values()), device=offsets.device)
    return dict(zip(SUMMARY_QUANTILES, offsets.float().quantile(levels).tolist(), strict=True))


class LearnedBands(nn.Module):
    """The thresholds of `poles.layers`. `poles` is a calibration's p5 to p95 band with its median."""

    def __init__(self, poles: Bands):
        super().__init__()
        self.layers = poles.layers
        self.writer = poles.writer
        self.register_buffer("median", poles.replacement.clone())
        self.register_buffer("width", (poles.high - poles.low).clamp(min=MIN_WIDTH))
        self.low_offset = nn.Parameter(torch.zeros_like(self.median))
        self.high_offset = nn.Parameter(torch.zeros_like(self.median))

    def low(self) -> PerLayerNeuron:
        return self.median + self.width * self.low_offset

    def high(self) -> PerLayerNeuron:
        return self.median + self.width * self.high_offset

    def cells_per_token(self) -> int:
        return self.median.numel()

    @torch.no_grad()
    def keep_median_inside(self) -> None:
        """Hold `lo` at or below the median and `hi` at or above it. Call after every optimizer step.

        A closed band can then open again. Thresholds that crossed by more than half a kernel would never get a
        gradient again.
        """
        self.low_offset.clamp_(max=0)
        self.high_offset.clamp_(min=0)

    @contextmanager
    def applied(self, model: PreTrainedModel, count: KeptCount, kernel_width: float) -> Iterator[None]:
        """`kernel_width` is in widths."""

        def rewrite(values: Activations, row: int) -> Activations:
            low, high = self.low()[row], self.high()[row]
            out, kept = BandGate.apply(values, low, high, self.median[row], kernel_width * self.width[row])
            count.add(self.layers[row], kept)
            return out

        with rewritten_activations(model, self.writer, self.layers, rewrite):
            yield

    @torch.no_grad()
    def summary(self) -> list[LayerSummary]:
        return [
            LayerSummary(
                layer=layer,
                fully_kept_neurons=int((self.low_offset[row] >= self.high_offset[row]).sum()),
                low_offset_quantiles=offset_quantiles(self.low_offset[row]),
                high_offset_quantiles=offset_quantiles(self.high_offset[row]),
            )
            for row, layer in enumerate(self.layers)
        ]

    def save(self, path: Path) -> None:
        """`thresholds.load_bands` reads this file with its default names."""
        tensors = {"lo": self.low(), "hi": self.high(), "replacement": self.median}
        save_thresholds(tensors, self.layers, self.writer, path)
