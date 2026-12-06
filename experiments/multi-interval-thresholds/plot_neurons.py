"""Sorted activations of chosen neurons, with each run's kept ranges marked. No GPU.

    uv run --with matplotlib python experiments/multi-interval-thresholds/plot_neurons.py \
        --grid runs/qwen3-poles-grid/percentiles.safetensors \
        --run "pairs seed 0=runs/qwen3-pairs-seed0-init0/thresholds.safetensors" \
        --run "pairs seed 1=runs/qwen3-pairs-seed1-init0/thresholds.safetensors" \
        --two-tail runs/qwen3-stable-seed0/thresholds.safetensors \
        --neuron 29:5007 --neuron 31:8365 --neuron 30:9446 --out neurons.png

- The curve is the neuron's calibration value at every grid percentile: its sorted activations.
- Each run's kept ranges inside the band: vertical edges (solid for the first run, dashed for the second) and a
  filled strip (top for the first run, bottom for the second). Gaps under `--gap` band widths are merged and ranges
  under `--min-width` are hidden. Gray dotted lines are the two-tail run's `lo` and `hi`.
- Every edge sits at its exact percentile on the grid. Edges and ranges are printed as text too.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from safetensors.torch import load_file

from ranges.intervals import disjoint_ranges, percentile_from_grid

SERIES = ["#257de0", "#f47230"]
STYLES = ["-", "--"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def merged_ranges(lo: float, hi: float, pairs: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in disjoint_ranges(lo, hi, pairs):
        if out and a - out[-1][1] < gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="name=path to a pairs thresholds file")
    parser.add_argument("--two-tail", type=Path)
    parser.add_argument("--neuron", action="append", required=True, help="layer:neuron")
    parser.add_argument("--gap", type=float, default=0.02, help="merge gaps narrower than this, in band widths")
    parser.add_argument("--min-width", type=float, default=0.02, help="hide ranges narrower than this, in band widths")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    grid_file = load_file(str(args.grid))
    levels, values, layers = grid_file["levels"], grid_file["values"], grid_file["layers"].tolist()
    runs = {name: load_file(path) for name, path in (r.split("=", 1) for r in args.run)}
    two_tail = load_file(str(args.two_tail)) if args.two_tail else None

    fig, axes = plt.subplots(1, len(args.neuron), figsize=(5.2 * len(args.neuron), 4.2), squeeze=False)
    for ax, spec in zip(axes[0], args.neuron):
        layer, neuron = (int(x) for x in spec.split(":"))
        row = layers.index(layer)
        curve = values[:, row, neuron]

        def pct(v: float) -> float:
            return float(percentile_from_grid(levels, curve[:, None], torch.tensor([[v]])))

        ax.plot(levels, curve, color=INK, linewidth=2)
        width = float(curve[levels.tolist().index(95.0)] - curve[levels.tolist().index(5.0)])
        print(f"layer {layer} neuron {neuron}")
        if two_tail is not None:
            run_row = two_tail["layers"].tolist().index(layer)
            lo, hi = float(two_tail["lo"][run_row, neuron]), float(two_tail["hi"][run_row, neuron])
            for edge in (lo, hi):
                ax.axvline(pct(edge), color=MUTED, linestyle=":", linewidth=1.5)
            print(f"  two-tail: keep below p{pct(lo):.1f}, keep above p{pct(hi):.1f}")
        for i, (name, run) in enumerate(runs.items()):
            run_row = run["layers"].tolist().index(layer)
            lo, hi = float(run["lo"][run_row, neuron]), float(run["hi"][run_row, neuron])
            pairs = list(zip(run["pair_lo"][:, run_row, neuron].tolist(), run["pair_hi"][:, run_row, neuron].tolist()))
            kept = [(a, b) for a, b in merged_ranges(lo, hi, pairs, args.gap * width) if b - a >= args.min_width * width]
            strip = (0.93, 1.0) if i == 0 else (0.0, 0.07)
            for a, b in kept:
                ax.axvspan(pct(a), pct(b), ymin=strip[0], ymax=strip[1], color=SERIES[i], alpha=0.8, linewidth=0)
                for edge in (a, b):
                    ax.axvline(pct(edge), color=SERIES[i], linestyle=STYLES[i], linewidth=1.2, alpha=0.8)
            text = ", ".join(f"p{pct(a):.1f}-p{pct(b):.1f}" for a, b in kept) or "none"
            print(f"  {name}: keep below p{pct(lo):.1f}, ranges {text}, keep above p{pct(hi):.1f}")
        ax.set_title(f"Layer {layer}, neuron {neuron}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Percentile of calibration activations", color=MUTED)
        ax.set_xlim(0, 100)
        lo_y, hi_y = float(curve[levels.tolist().index(1.0)]), float(curve[levels.tolist().index(99.0)])
        pad = 0.1 * (hi_y - lo_y)
        ax.set_ylim(lo_y - pad, hi_y + pad)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0][0].set_ylabel("Activation (MLP down-projection input)", color=MUTED)
    handles = [plt.Line2D([], [], color=INK, linewidth=2, label="sorted activations")]
    handles += [plt.Line2D([], [], color=SERIES[i], linestyle=STYLES[i], label=f"{name}: kept range ({'top' if i == 0 else 'bottom'} strip)") for i, name in enumerate(runs)]
    if two_tail is not None:
        handles.append(plt.Line2D([], [], color=MUTED, linestyle=":", label="two-tail lo / hi"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.out, dpi=150)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
