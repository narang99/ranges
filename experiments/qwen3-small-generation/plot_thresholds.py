"""Histograms of learned two-tail thresholds across all neurons, in calibration percentile units. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/plot_thresholds.py \
        --run runs/qwen3-0.6b-two-tail-overfit-humaneval2 --out experiments/qwen3-small-generation/overfit

- Each neuron's `lo` and `hi` are read as percentiles of its own calibration activations
  (`ranges.artifacts.qwen3_0_6b_poles()`, WikiText-2 train), interpolating between 0.5-point grid levels.
  Values outside the calibration range read as 0 or 100.
- Left panel: `lo`, where values below are kept. Right panel: `hi`, where values above are kept.
  Gray dashed lines are the starting p5 and p95.
- Neurons with `lo >= hi` are never ablated. They are counted and drawn in both panels.
- Active share is the last training step's share of kept cells, on the training text; it is printed.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid

INK, MUTED, BAR = "#1f1f1f", "#6b6b6b", "#257de0"


def threshold_percentiles(run: dict[str, torch.Tensor], grid_file: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lo percentile, hi percentile, layer) per neuron, flattened over layers."""
    levels, values, grid_layers = grid_file["levels"].float(), grid_file["values"].float(), grid_file["layers"].tolist()
    lo, hi, layer_of = [], [], []
    for row, layer in enumerate(run["layers"].tolist()):
        curve = values[:, grid_layers.index(layer)]
        both = percentile_from_grid(levels, curve, torch.stack([run["lo"][row].float(), run["hi"][row].float()]))
        lo.append(both[0].numpy())
        hi.append(both[1].numpy())
        layer_of.append(np.full(both.shape[1], layer))
    return np.concatenate(lo), np.concatenate(hi), np.concatenate(layer_of)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder with thresholds.safetensors and training.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=float, default=0.5, help="bin width in percentile points")
    args = parser.parse_args()

    run = load_file(str(args.run / "thresholds.safetensors"))
    lo, hi, layer = threshold_percentiles(run, load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors")))
    training = json.loads((args.run / "training.json").read_text())
    last = training["steps"][-1]
    never = lo >= hi
    print(f"{len(lo)} neurons; never ablated (lo >= hi): {int(never.sum())}")
    print(f"active share on the training text: first step {training['steps'][0]['active_share']:.4f}, last step {last['active_share']:.4f}; KL {training['steps'][0]['kl']:.4f} -> {last['kl']:.4f}")
    print(f"lo percentile: median {np.median(lo):.2f}, p10 {np.percentile(lo, 10):.2f}, p90 {np.percentile(lo, 90):.2f}")
    print(f"hi percentile: median {np.median(hi):.2f}, p10 {np.percentile(hi, 10):.2f}, p90 {np.percentile(hi, 90):.2f}")
    print("per layer, median lo / hi percentile:")
    print("  " + ", ".join(f"L{k}: {np.median(lo[layer == k]):.1f}/{np.median(hi[layer == k]):.1f}" for k in np.unique(layer)))

    bins = np.arange(0, 100 + args.bin, args.bin)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, values, start, title in [
        (axes[0], lo, 5, "Lower threshold lo (keep below)"),
        (axes[1], hi, 95, "Upper threshold hi (keep above)"),
    ]:
        ax.hist(values, bins=bins, color=BAR, linewidth=0)
        ax.axvline(start, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(start, 1.0, f" start p{start}", color=MUTED, fontsize=9, transform=ax.get_xaxis_transform(), va="top")
        ax.set_title(f"{title}: median p{np.median(values):.1f}", loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Percentile of the neuron's calibration activations", color=MUTED)
        ax.set_yscale("log")
        ax.tick_params(colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Neurons (log scale)", color=MUTED)
    fig.suptitle(
        f"{args.run.name}: {len(lo)} neurons, 28 layers. Active share {last['active_share']:.3f}, KL {last['kl']:.3f} "
        f"(last step, training text). Never ablated: {int(never.sum())}",
        x=0.01, ha="left", color=INK, fontsize=10,
    )
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"thresholds_{args.run.name}.png"
    fig.savefig(path, dpi=160)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
