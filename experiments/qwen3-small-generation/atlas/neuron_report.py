"""One neuron's atlas: where it fires in each range of the gate, with every example in its sentence. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/atlas/neuron_report.py --neuron 1940

- Reads runs/qwen3-0.6b-atlas-l27/ (from `scripts/layer_atlas.py`): the atlas, token positions, the texts, and the
  full activations (for each example's value).
- Ranges are the gate's (the overfit two-tail gate): below `lo` (kept), between (replaced by the median), above `hi`
  (kept). Values are shown as calibration percentiles and raw.
- Each example shows its whole sentence, or for code its line with the line before, with the token in ⟦ ⟧.
- Writes `neuron_<n>.md` and `neuron_<n>_hist.png` into this folder.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid

HERE = Path(__file__).parent
RUN = Path("runs/qwen3-0.6b-atlas-l27")
RANGES = ("below", "between", "above")
INK, MUTED = "#1f1f1f", "#6b6b6b"
SERIES = {"general text": "#257de0", "code (HumanEval)": "#f47230"}


def token_strings(tokenizer, ids: list[int]) -> list[str]:
    return [tokenizer.decode([t]) for t in ids]


def context(pieces: list[str], position: int, is_code: bool, limit: int = 300) -> str:
    """The sentence (prose) or the line plus the line before (code) around the token, token in ⟦ ⟧."""
    before, token, after = "".join(pieces[:position]), pieces[position], "".join(pieces[position + 1 :])
    if is_code:
        start = before.rfind("\n", 0, max(before.rfind("\n"), 0)) + 1
        end = after.find("\n")
    else:
        start = max(before.rfind(". "), before.rfind("\n"), before.rfind("? "), before.rfind("! ")) + 1
        ends = [i for i in (after.find(". "), after.find("\n"), after.find("? "), after.find("! ")) if i >= 0]
        end = min(ends) + 1 if ends else len(after)
    left = before[start:][-limit:]
    right = after[: end if end >= 0 else len(after)][:limit]
    return (left + "⟦" + token + "⟧" + right).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=int, required=True)
    parser.add_argument("--show", type=int, default=15, help="examples per list")
    args = parser.parse_args()
    n = args.neuron

    atlas = load_file(str(RUN / "atlas.safetensors"))
    tokens = load_file(str(RUN / "tokens.safetensors"))
    rows = [json.loads(line) for line in (RUN / "rows.jsonl").read_text().splitlines()]
    meta = json.loads((RUN / "meta.json").read_text())
    layer = meta["layer"]
    with safe_open(str(RUN / "activations.safetensors"), "pt") as f:
        column = f.get_slice("values")[:, n : n + 1].float()[:, 0]
    grid = load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors"))
    curve = grid["values"][:, grid["layers"].tolist().index(layer), n : n + 1].float()
    pct = percentile_from_grid(grid["levels"].float(), curve, column[:, None])[:, 0]
    tokenizer = AutoTokenizer.from_pretrained(meta["model"]["name"])
    pieces_cache: dict[int, list[str]] = {}

    def example(index: int) -> str:
        row, position = int(tokens["row"][index]), int(tokens["position"][index])
        if row not in pieces_cache:
            pieces_cache[row] = token_strings(tokenizer, rows[row]["ids"])
        source = rows[row]["source"]
        text = context(pieces_cache[row], position, source != "wikitext").replace("|", "\\|").replace("\n", " ⏎ ")
        return f"| p{pct[index]:.1f} ({column[index]:+.3f}) | {source} | {text} |"

    lo_pct, hi_pct = float(atlas["lo_pct"][n]), float(atlas["hi_pct"][n])
    count = atlas["count"][:, :, n]  # [source, range]
    lines = [
        f"# Layer {layer} MLP neuron {n}: atlas on the intact model",
        "",
        f"- Gate ({meta['gate']['name']}): keeps below p{lo_pct:.1f} ({float(atlas['lo'][n]):+.3f}) and above "
        f"p{hi_pct:.1f} ({float(atlas['hi'][n]):+.3f}); replaces values between with the median.",
        "- Percentiles are of the neuron's calibration activations (WikiText-2 train). Token in ⟦ ⟧; ⏎ is a newline.",
        "",
        "| source | below lo | between | above hi |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c, name in enumerate(("general text", "code (HumanEval)")):
        total = int(count[c].sum())
        lines.append(f"| {name} ({total} tokens) | " + " | ".join(f"{int(count[c, r])} ({100 * count[c, r] / max(total, 1):.1f}%)" for r in range(3)) + " |")
    titles = {"below": f"Below p{lo_pct:.1f} (kept, low tail)", "between": "Between (replaced)", "above": f"Above p{hi_pct:.1f} (kept, high tail)"}
    kinds = {"extreme": {"below": "lowest values", "between": "nearest the median", "above": "highest values"}, "random": None}
    for r in RANGES:
        lines += ["", f"## {titles[r]}"]
        for kind in ("extreme", "random"):
            picks = [int(i) for i in atlas[f"{r}_{kind}"][n].tolist() if i >= 0][: args.show]
            label = kinds["extreme"][r] if kind == "extreme" else "random tokens in this range"
            lines += ["", f"### {label} ({len(picks)})", "", "| value | source | context |", "| ---: | --- | --- |"]
            lines += [example(i) for i in picks]
    out = HERE / f"neuron_{n}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"[saved] {out}")

    fig, ax = plt.subplots(figsize=(9, 4))
    centers = np.arange(200) * 0.5 + 0.25
    for c, (name, color) in enumerate(SERIES.items()):
        h = atlas["hist"][c, n].numpy().astype(float)
        ax.plot(centers, h / max(h.sum(), 1), color=color, linewidth=2, label=f"{name} ({int(h.sum())} tokens)")
    for edge, text in ((lo_pct, "lo"), (hi_pct, "hi")):
        ax.axvline(edge, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(edge, 1.0, f" {text} p{edge:.1f}", color=MUTED, fontsize=9, transform=ax.get_xaxis_transform(), va="top")
    ax.set_yscale("log")
    ax.set_xlabel("Percentile of the neuron's calibration activations", color=MUTED)
    ax.set_ylabel("Share of tokens per 0.5-point bin (log)", color=MUTED)
    ax.set_title(f"Layer {layer} neuron {n}, intact model", loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / f"neuron_{n}_hist.png", dpi=160)
    print(f"[saved] {HERE / f'neuron_{n}_hist.png'}")


if __name__ == "__main__":
    main()
