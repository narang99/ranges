"""Layer x head heatmaps of attention-head DLA at HumanEval/2 ` return`: intact, and each model's change. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/overfit/plot_head_dla.py --readout diff

- Reads `head_dla_HumanEval-2.safetensors` (from `head_dla.py`) and the sink classification (`head_sinks.py`).
- Panel 1: each head's DLA in the intact model. Panels 2 and 3: learned minus intact, p5/p95 minus intact.
  All signed, so diverging colours around 0 (red raises ` number`), one shared symmetric scale for the three panels.
- Sink heads are marked with a dot. A thin line separates the key/value pairs (two query heads share one).
- Writes `head_dla_HumanEval-2_<readout>.png`.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from safetensors.numpy import load_file

HERE = Path(__file__).parent
INK, MUTED = "#1f1f1f", "#6b6b6b"
TITLES = {"diff": "' number' minus ' '", "logprob": "log-probability of ' number' (first order)"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--readout", choices=list(TITLES), default="diff")
    args = parser.parse_args()
    d = load_file(str(HERE / "head_dla_HumanEval-2.safetensors"))
    sink = load_file(str(HERE / "head_sinks_HumanEval-2.safetensors"))["sink"].astype(bool)
    intact = d[f"intact.{args.readout}"]
    panels = [
        (intact, f"Intact: each head's DLA on {TITLES[args.readout]} (sum {intact.sum():+.2f})"),
        (d[f"learned.{args.readout}"] - intact, f"Learned minus intact (learned sum {d[f'learned.{args.readout}'].sum():+.2f})"),
        (d[f"p5-p95.{args.readout}"] - intact, f"p5/p95 minus intact (p5/p95 sum {d[f'p5-p95.{args.readout}'].sum():+.2f})"),
    ]
    limit = max(np.abs(v).max() for v, _ in panels)
    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
    rows, cols = np.nonzero(sink)
    for ax, (values, title) in zip(axes, panels):
        image = ax.imshow(values, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit), origin="lower",
                          interpolation="nearest")
        ax.scatter(cols, rows, s=4, color=MUTED, marker="o", linewidths=0)
        for k in range(1, values.shape[1] // 2):
            ax.axvline(2 * k - 0.5, color="white", linewidth=0.6)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("head (dot: sink head)", color=MUTED)
        ax.set_xticks(range(values.shape[1]))
        ax.tick_params(colors=MUTED, labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("layer", color=MUTED)
    axes[0].set_yticks(range(0, intact.shape[0], 3))
    bar = fig.colorbar(image, ax=axes, pad=0.01, fraction=0.02)
    bar.set_label("logits (red raises ' number')", color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    out = HERE / f"head_dla_HumanEval-2_{args.readout}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
