"""Heatmap of the harmless-edit baseline next to the gated models' attention KL, at HumanEval/2. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/overfit/plot_perturb_attention_kl.py

- Reads `perturb_attention_kl_HumanEval-2.safetensors` (intact model, original vs one-word edits) and
  `attention_kl_HumanEval-2.safetensors` (intact vs p5/p95 and learned models).
- Baseline cell: mean over the edits of KL(original || edited), averaged over heads, counting only edits made before
  that query token (an edit cannot change attention at earlier queries). Queries before every edit are grey.
- All three panels share one logarithmic colour scale (the earlier heatmaps' range), so the same colour is the same KL.
- Writes `perturb_attention_kl_HumanEval-2.png`.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from safetensors.numpy import load_file

HERE = Path(__file__).parent
INK, MUTED = "#1f1f1f", "#6b6b6b"
FLOOR = 1e-3


def main() -> None:
    edits = load_file(str(HERE / "perturb_attention_kl_HumanEval-2.safetensors"))
    gated = load_file(str(HERE / "attention_kl_HumanEval-2.safetensors"))
    meta = json.loads((HERE / "attention_kl_HumanEval-2.json").read_text())
    tokens, position = meta["tokens"], meta["return_position"]
    names = [k for k in edits if not k.endswith(".position")]

    stacked = []
    for name in names:
        per_query = edits[name].mean(1).copy()  # [layer, query]
        per_query[:, : int(edits[f"{name}.position"][0])] = np.nan
        stacked.append(per_query)
    with np.errstate(all="ignore"):
        baseline = np.nanmean(np.stack(stacked), 0)
    after = np.concatenate([edits[n][:, :, int(edits[f"{n}.position"][0]):].ravel() for n in names])
    top = max(gated["p5-p95"].mean(1).max(), gated["learned"].mean(1).max())

    panels = [
        (baseline, f"Harmless edits, intact model (mean over {len(names)} one-word edits, queries after the edit): "
                   f"mean KL {after.mean():.3f}"),
        (gated["learned"].mean(1), f"Learned model vs intact: mean KL {gated['learned'].mean():.3f}"),
        (gated["p5-p95"].mean(1), f"p5/p95 model vs intact: mean KL {gated['p5-p95'].mean():.3f}"),
    ]
    labels = [repr(t)[1:-1] for t in tokens]
    fig, axes = plt.subplots(3, 1, figsize=(18, 15), sharex=True)
    colours = plt.get_cmap("Blues").copy()
    colours.set_bad("#d9d9d9")
    for ax, (values, title) in zip(axes, panels):
        image = ax.imshow(np.ma.masked_invalid(np.clip(values, FLOOR, None)), aspect="auto", cmap=colours,
                          norm=LogNorm(FLOOR, top), origin="lower", interpolation="nearest")
        bar = fig.colorbar(image, ax=ax, pad=0.01)
        bar.ax.tick_params(colors=MUTED, labelsize=8)
        bar.set_label("KL (nats), mean over heads", color=MUTED)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_ylabel("layer", color=MUTED)
        ax.set_yticks(range(0, values.shape[0], 3))
        ax.axvline(position, color=INK, linewidth=1, linestyle="--")
        for name in names:
            ax.axvline(int(edits[f"{name}.position"][0]), color=MUTED, linewidth=0.8, linestyle=":")
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xticks(range(len(labels)))
    axes[-1].set_xticklabels(labels, rotation=90, fontsize=7, family="monospace")
    axes[-1].set_xlabel("query token (dashed: ' return'; dotted: the edited tokens)", color=MUTED)
    fig.tight_layout()
    out = HERE / "perturb_attention_kl_HumanEval-2.png"
    fig.savefig(out, dpi=130)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
