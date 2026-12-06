"""Heatmaps of attention-pattern KL against intact, per layer and query token, at HumanEval/2. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/overfit/plot_attention_kl.py

- Reads `attention_kl_HumanEval-2.*` (from `attention_kl.py`). Each cell: KL(intact || model) of one query token's
  attention over earlier tokens, averaged over the 16 heads.
- Panels 1 and 2 (p5/p95, learned): KL is never negative, so a sequential colour scale, logarithmic because the values
  span several orders of magnitude, shared between the two panels.
- Panel 3: p5/p95 minus learned, diverging around 0: red where the p5/p95 model's attention moved further from intact,
  blue where the learned model's did. Clipped at the 99th percentile of |difference| so a few cells do not wash it out.
- `--heads non-sink` (or `sink`) averages only over the heads `head_sinks.py` classed that way; a layer with none
  of them is left blank (grey).
- Writes `attention_kl_HumanEval-2.png` (or `attention_kl_HumanEval-2_<heads>.png`).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from safetensors.numpy import load_file

HERE = Path(__file__).parent
INK, MUTED = "#1f1f1f", "#6b6b6b"
FLOOR = 1e-3  # KL below this shows as the lightest colour


def head_mean(kl: np.ndarray, heads: np.ndarray) -> np.ndarray:
    """Mean over the selected heads of each layer: [layer, head, query] -> [layer, query]; NaN where a layer has none."""
    count = heads.sum(1)[:, None]
    total = (kl * heads[:, :, None]).sum(1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", choices=["all", "non-sink", "sink"], default="all")
    args = parser.parse_args()
    kl = load_file(str(HERE / "attention_kl_HumanEval-2.safetensors"))
    meta = json.loads((HERE / "attention_kl_HumanEval-2.json").read_text())
    tokens, position = meta["tokens"], meta["return_position"]
    heads = np.ones(kl["learned"].shape[:2], dtype=bool)
    if args.heads != "all":
        sink = load_file(str(HERE / "head_sinks_HumanEval-2.safetensors"))["sink"].astype(bool)
        heads = ~sink if args.heads == "non-sink" else sink
    p5p95, learned = head_mean(kl["p5-p95"], heads), head_mean(kl["learned"], heads)  # [layer, query]
    difference = p5p95 - learned
    top = np.nanmax([p5p95, learned])
    clip = float(np.nanpercentile(np.abs(difference), 99))
    selected = {name: kl[name][heads].mean() for name in ("p5-p95", "learned")}
    label = "" if args.heads == "all" else f", {args.heads} heads only ({int(heads.sum())} of {heads.size})"

    labels = [repr(t)[1:-1] for t in tokens]
    fig, axes = plt.subplots(3, 1, figsize=(18, 15), sharex=True)
    panels = [
        (p5p95, f"KL(intact || p5/p95 model): mean {selected['p5-p95']:.3f}{label}", "Blues", LogNorm(FLOOR, top)),
        (learned, f"KL(intact || learned model): mean {selected['learned']:.3f}{label}", "Blues", LogNorm(FLOOR, top)),
        (difference, "p5/p95 minus learned (red: p5/p95 further from intact; blue: learned further)", "RdBu_r",
         TwoSlopeNorm(0, -clip, clip)),
    ]
    for ax, (values, title, cmap, norm) in zip(axes, panels):
        shown = np.clip(values, FLOOR, None) if isinstance(norm, LogNorm) else np.clip(values, -clip, clip)
        colours = plt.get_cmap(cmap).copy()
        colours.set_bad("#d9d9d9")
        image = ax.imshow(np.ma.masked_invalid(shown), aspect="auto", cmap=colours, norm=norm, origin="lower",
                          interpolation="nearest")
        bar = fig.colorbar(image, ax=ax, pad=0.01)
        bar.ax.tick_params(colors=MUTED, labelsize=8)
        bar.set_label("KL (nats), mean over heads" if isinstance(norm, LogNorm) else "difference in KL (nats)", color=MUTED)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_ylabel("layer", color=MUTED)
        ax.set_yticks(range(0, values.shape[0], 3))
        ax.axvline(position, color=INK, linewidth=1, linestyle="--")
        ax.axvline(meta["prompt_tokens"] - 0.5, color=MUTED, linewidth=1, linestyle=":")
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xticks(range(len(labels)))
    axes[-1].set_xticklabels(labels, rotation=90, fontsize=7, family="monospace")
    axes[-1].set_xlabel("query token (dashed: ' return', predicts ' number'; dotted: start of the completion)", color=MUTED)
    fig.tight_layout()
    out = HERE / ("attention_kl_HumanEval-2.png" if args.heads == "all" else f"attention_kl_HumanEval-2_{args.heads}.png")
    fig.savefig(out, dpi=130)
    print(f"[saved] {out}; difference clipped at ±{clip:.3f}")


if __name__ == "__main__":
    main()
