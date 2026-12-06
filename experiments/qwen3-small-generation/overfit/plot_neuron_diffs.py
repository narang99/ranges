"""Heatmaps of per-neuron activation differences between models, in calibration percentile points. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/overfit/plot_neuron_diffs.py

- Input: `neurons_HumanEval-2.safetensors` from `capture_neurons.py` (MLP down-projection inputs, after any gate).
- Each value is read as a percentile of its neuron's calibration activations (`ranges.artifacts.qwen3_0_6b_poles()`),
  so a difference of 20 means the neuron moved 20 percentile points of its usual range.
  Values outside the calibration range read as 0 or 100.
- Rows are layers (`<layer>-mlp`), columns are the 3072 neurons in index order.
- One figure per position, with three panels: intact − p5/p95, intact − learned, learned − p5/p95.
- Color: diverging, white at 0, one shared symmetric scale. It is linear up to `--linear` points and logarithmic beyond,
  so small and large moves both show.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from safetensors.torch import load_file

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid

HERE = Path(__file__).parent
INK, MUTED = "#1f1f1f", "#6b6b6b"
DIVERGING = LinearSegmentedColormap.from_list("diff", ["#0b2f66", "#257de0", "#ffffff", "#f47230", "#7a2e05"])
PAIRS = [("intact", "p5-p95"), ("intact", "learned"), ("learned", "p5-p95")]


def as_percentiles(values: torch.Tensor, grid_file: dict[str, torch.Tensor]) -> np.ndarray:
    """values [position, layer, neuron] -> percentiles, same shape."""
    levels, grid = grid_file["levels"].float(), grid_file["values"].float()
    out = torch.stack([percentile_from_grid(levels, grid[:, layer], values[:, layer]) for layer in range(values.shape[1])], dim=1)
    return out.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linear", type=float, default=2.0, help="percentile points of the linear part of the color scale")
    args = parser.parse_args()
    acts = load_file(str(HERE / "neurons_HumanEval-2.safetensors"))
    meta = json.loads((HERE / "neurons_HumanEval-2.json").read_text())
    grid = load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors"))
    pct = {name: as_percentiles(acts[f"{name}.mlp"], grid) for name in ("intact", "p5-p95", "learned")}
    n_layers = pct["intact"].shape[1]
    labels = [f"{k}-mlp" for k in range(n_layers)]
    norm = SymLogNorm(linthresh=args.linear, vmin=-100, vmax=100, base=10)

    for p, (name, index) in enumerate(meta["positions"].items()):
        token = meta["tokens"][index]
        fig, axes = plt.subplots(3, 1, figsize=(15, 13), sharex=True)
        for ax, (a, b) in zip(axes, PAIRS):
            diff = pct[a][p] - pct[b][p]
            image = ax.imshow(diff, aspect="auto", cmap=DIVERGING, norm=norm, interpolation="nearest")
            moved = np.abs(diff) >= 10
            ax.set_title(
                f"{a} − {b}: mean |diff| {np.abs(diff).mean():.1f} points, {moved.mean() * 100:.1f}% of neurons moved 10+ points",
                loc="left", color=INK, fontsize=10,
            )
            ax.set_yticks(range(n_layers), labels, fontsize=6, color=INK)
            ax.tick_params(colors=MUTED)
            for side in ax.spines.values():
                side.set_visible(False)
            print(f"[{name} {token!r}] {a} - {b}: mean |diff| {np.abs(diff).mean():.2f}, moved 10+ {moved.mean():.3f}; "
                  f"per layer mean |diff| " + " ".join(f"{np.abs(diff[k]).mean():.1f}" for k in range(n_layers)))
        axes[-1].set_xlabel("MLP neuron index (down-projection input)", color=MUTED)
        bar = fig.colorbar(image, ax=axes, fraction=0.02, pad=0.01)
        bar.set_label("Difference in percentile points of the neuron's calibration range (symmetric log scale)", color=MUTED)
        fig.suptitle(
            f"HumanEval/2, token {index} {token!r}" + (" (predicts ' number'; p5/p95 diverges here)" if name == "return" else "")
            + ". Every model reads the intact text.",
            x=0.01, ha="left", color=INK, fontsize=11,
        )
        out = HERE / f"neuron_diffs_{name}.png"
        fig.savefig(out, dpi=150)
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()
