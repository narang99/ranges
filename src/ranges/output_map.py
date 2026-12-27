"""A trained map after top-k MLP neurons: the "sparsified MLP" of Shabalin and Piotrowski (arXiv 2610.24521).

The comparison arm for the band gate. Per layer and token, the `k` neurons with the largest |a| stay and the others
become 0 (`ablation.TopKAblation`). Then the MLP output `y` becomes `y W + b`, with one `W` and `b` per layer.
- The band gate trains two numbers per neuron. This map trains a d_model x d_model matrix per layer.
- `W` starts at the identity and `b` at 0, so training starts from the untrained top-k model.

Training is in `ranges.map_training`.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .artifacts import required
from .model import Residual


class OutputMaps(nn.Module):
    """One linear map `y W + b` per layer, on the output of the down-projection."""

    def __init__(self, layers: list[int], d_model: int):
        super().__init__()
        self.layers = layers
        # One matrix per layer, not one stacked tensor: Muon only takes 2-D parameters.
        self.weight = nn.ParameterList([nn.Parameter(torch.eye(d_model)) for _ in layers])
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in layers])

    def apply_to(self, output: Residual, row: int) -> Residual:
        """`row` is the position of the layer in `layers`."""
        return output @ self.weight[row].to(output.dtype) + self.bias[row].to(output.dtype)

    def save(self, path: Path, metadata: dict[str, str]) -> None:
        tensors = {"weight": torch.stack(list(self.weight)), "bias": torch.stack(list(self.bias))}
        stored = {name: tensor.detach().float().cpu().contiguous() for name, tensor in tensors.items()}
        save_file(stored | {"layers": torch.tensor(self.layers)}, str(path), metadata=metadata)

    @classmethod
    def load(cls, path: Path, device: str | torch.device) -> "OutputMaps":
        tensors = load_file(str(required(path)), device=str(device))
        n_layers, d_model = tensors["bias"].shape
        # Files from before the refactor of 2026-12-28 have no `layers`. They always covered every layer from 0.
        layers = tensors["layers"].tolist() if "layers" in tensors else list(range(n_layers))
        maps = cls(layers, d_model).to(device)
        with torch.no_grad():
            for row in range(len(maps.layers)):
                maps.weight[row].copy_(tensors["weight"][row])
                maps.bias[row].copy_(tensors["bias"][row])
        return maps.requires_grad_(False)
