"""The neurons of one layer with the largest activation differences between models, in percentile points. No GPU.

    uv run python experiments/qwen3-small-generation/overfit/top_neurons.py --layer 27 --position number --top 15

- Reads `neurons_HumanEval-2.safetensors` (MLP down-projection inputs after any gate) and the calibration grid.
- For each comparison, lists the top neurons by |difference| with each model's percentile and raw value, and each
  gate's kept range for that neuron.
- Kept ranges: a gate keeps values below its `lo` or above its `hi` and replaces those in between.
- Near-constant neurons are skipped: where the two models' raw values differ by less than `--min-raw` the percentile
  difference is an artifact of tied grid values (a neuron that is ~0 on most tokens reads as any percentile in the tie).
- Writes the tables to `top_neurons_L<layer>_<position>.md` next to this script.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid

HERE = Path(__file__).parent
PAIRS = [("intact", "p5-p95"), ("intact", "learned"), ("learned", "p5-p95")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--position", default="number", choices=["return", "number"])
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--min-raw", type=float, default=0.01, help="skip neurons whose raw values differ by less")
    args = parser.parse_args()

    acts = load_file(str(HERE / "neurons_HumanEval-2.safetensors"))
    meta = json.loads((HERE / "neurons_HumanEval-2.json").read_text())
    p = list(meta["positions"]).index(args.position)
    poles_dir = qwen3_0_6b_poles()
    grid = load_file(str(poles_dir / "percentiles.safetensors"))
    poles = load_file(str(poles_dir / "thresholds.safetensors"))
    learned = load_file("runs/qwen3-0.6b-two-tail-overfit-humaneval2/thresholds.safetensors")
    levels, curve = grid["levels"].float(), grid["values"][:, args.layer].float()

    def pct(values: torch.Tensor) -> torch.Tensor:
        return percentile_from_grid(levels, curve, values[None])[0]

    raw = {name: acts[f"{name}.mlp"][p, args.layer] for name in ("intact", "p5-p95", "learned")}
    percent = {name: pct(v) for name, v in raw.items()}
    row = learned["layers"].tolist().index(args.layer)
    gates = {
        "p5-p95": (poles["p5"][args.layer], poles["p95"][args.layer]),
        "learned": (learned["lo"][row].float(), learned["hi"][row].float()),
    }
    gate_pct = {name: (pct(lo), pct(hi)) for name, (lo, hi) in gates.items()}

    token = meta["tokens"][meta["positions"][args.position]]
    lines = [f"# Layer {args.layer} MLP, HumanEval/2 token {meta['positions'][args.position]} {token!r}", ""]
    lines.append("Percentiles are of the neuron's calibration activations; raw values in parentheses. Each model reads the "
                 "intact text; values are what the down projection receives (after the gate). A gate keeps values below `lo` or "
                 "above `hi` and replaces the rest with the median (p50).")
    for a, b in PAIRS:
        diff = percent[a] - percent[b]
        real = (raw[a] - raw[b]).abs() >= args.min_raw
        ranked = (diff.abs() * real).argsort(descending=True)[: args.top].tolist()
        lines += ["", f"## {a} − {b}", "",
                  f"Skipped as near-constant (raw difference under {args.min_raw}): {int((~real).sum())} of {len(real)} neurons.", "",
                  "| neuron | diff (pts) | intact | p5/p95 model | learned model | p5/p95 keeps | learned keeps |",
                  "| ---: | ---: | --- | --- | --- | --- | --- |"]
        for n in ranked:
            cells = [f"p{percent[m][n]:.1f} ({raw[m][n]:+.3f})" for m in ("intact", "p5-p95", "learned")]
            keeps = [f"< p{gate_pct[g][0][n]:.1f} ({gates[g][0][n]:+.3f}) or > p{gate_pct[g][1][n]:.1f} ({gates[g][1][n]:+.3f})"
                     for g in ("p5-p95", "learned")]
            lines.append(f"| {n} | {diff[n]:+.1f} | " + " | ".join(cells) + " | " + " | ".join(keeps) + " |")
    out = HERE / f"top_neurons_L{args.layer}_{args.position}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
