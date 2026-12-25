"""The thresholds file: one row per layer and one column per neuron.

- A calibration (`scripts/poles.py`) stores the percentiles `p5`, `p50` and `p95`.
- A trained gate (`scripts/train_bands.py`) stores `lo`, `hi` and `replacement`.
- Both store `layers`, and the writer in the metadata. So one loader reads a learned gate and a fixed percentile band.
"""

from pathlib import Path
from typing import NamedTuple

import torch
from jaxtyping import Float
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from .artifacts import required
from .config import Writer

PerLayerNeuron = Float[Tensor, "layer neuron"]


class Bands(NamedTuple):
    """Per neuron: values strictly between `low` and `high` are set to `replacement`."""

    layers: list[int]
    low: PerLayerNeuron
    high: PerLayerNeuron
    replacement: PerLayerNeuron
    writer: Writer = "mlp"

    def select(self, layers: list[int]) -> "Bands":
        """The rows of `layers`, in that order."""
        if missing := set(layers) - set(self.layers):
            raise ValueError(f"No thresholds for layers {sorted(missing)}. The file has {self.layers}")
        rows = [self.layers.index(layer) for layer in layers]
        return Bands(layers, self.low[rows], self.high[rows], self.replacement[rows], self.writer)


def load_bands(
    path: Path,
    writer: Writer,
    device: str | torch.device,
    low: str = "lo",
    high: str = "hi",
    replacement: str = "replacement",
) -> Bands:
    with safe_open(required(path), framework="pt", device=str(device)) as file:
        stored_writer = (file.metadata() or {}).get("writer", "mlp")
        if stored_writer != writer:
            raise ValueError(f"{path} contains {stored_writer} thresholds, but the run selects {writer}")
        if "pair_lo" in file.keys():
            raise ValueError(
                f"{path} is a gate with keep intervals, which this code would misread as a plain band. "
                "Score it with the code at tag exp/open-start-intervals"
            )
        layers = file.get_tensor("layers").tolist()
        return Bands(layers, *(file.get_tensor(name).float() for name in (low, high, replacement)), writer)


def load_poles(path: Path, writer: Writer, device: str | torch.device) -> Bands:
    """The p5 to p95 band of a calibration, with the median as the replacement."""
    return load_bands(path, writer, device, "p5", "p95", "p50")


def save_thresholds(tensors: dict[str, PerLayerNeuron], layers: list[int], writer: Writer, path: Path) -> None:
    stored = {name: values.detach().cpu().contiguous() for name, values in tensors.items()}
    save_file(stored | {"layers": torch.tensor(layers)}, str(path), metadata={"writer": writer})
