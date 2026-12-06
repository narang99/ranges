"""How the deviation contributions of a target's replaced writers are spread, by the writers' percentile. No GPU.

    uv run python experiments/qwen3-small-generation/overfit/writer_spread.py --layer 27 --neuron 937 --token return

- Reads `writer_detail_HumanEval-2_L<layer>_<neuron>_<token>.safetensors` (from `writer_detail.py`), the learned gate
  and the calibration percentile grid.
- Deviation of writer m on the target's gate (or up) input: (a_m - median_m) * reach_m, what replacing m by its median
  would remove (direct path). `replaced`: m strictly inside its learned band at this token.
- Bins writers by their own value's calibration percentile. Per bin: count, net deviation, |deviation| mass.
- Also: how few replaced writers carry half of the |deviation| mass; their net against the random-sign scale
  sqrt(sum of squares) (the size of a net sum if signs were independent); and the net by layer.
- Writes `writer_spread_HumanEval-2_L<layer>_<neuron>_<token>.md`.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid

HERE = Path(__file__).parent
EDGES = [0, 1, 2.5, 5, 10, 25, 40, 60, 75, 90, 95, 97.5, 99, 100.01]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--neuron", type=int, default=937)
    parser.add_argument("--token", default="return")
    args = parser.parse_args()
    stem = f"HumanEval-2_L{args.layer}_{args.neuron}_{args.token}"
    d = load_file(str(HERE / f"writer_detail_{stem}.safetensors"))
    gate = load_file("runs/qwen3-0.6b-two-tail-overfit-humaneval2/thresholds.safetensors")
    grid = load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors"))
    upstream = list(range(args.layer))
    a = d["value"]
    lo, hi, median = gate["lo"][upstream].float(), gate["hi"][upstream].float(), gate["replacement"][upstream].float()
    replaced = (a > lo) & (a < hi)
    levels = grid["levels"].float()
    pct = torch.stack([percentile_from_grid(levels, grid["values"][:, j].float(), a[j][None])[0] for j in upstream])

    lines = [f"# Replaced writers of {args.layer}.{args.neuron} at ' {args.token}' (intact model, HumanEval/2)", "",
             f"Target value {float(d['target_value'][0]):+.3f}; gate input {float(d['input_gate'][0]):+.3f}, up input "
             f"{float(d['input_up'][0]):+.3f}. Deviation = (a - median) * reach: what replacing the writer removes "
             "(direct path). Writers binned by their own percentile.", ""]
    for half in ("gate", "up"):
        dev = (a - median) * d[f"reach_{half}"]
        mass = dev.abs()
        lines += [f"## {half} input", "",
                  "| writer percentile | replaced: n | replaced: net deviation | replaced: share of replaced \\|dev\\| | "
                  "kept: n | kept: net deviation |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        total_mass = float(mass[replaced].sum())
        for low, high in zip(EDGES[:-1], EDGES[1:]):
            b = (pct >= low) & (pct < high)
            r, k = b & replaced, b & ~replaced
            lines.append(f"| p{low:g}-{min(high, 100):g} | {int(r.sum())} | {float(dev[r].sum()):+.3f} | "
                         f"{float(mass[r].sum()) / total_mass:.2f} | {int(k.sum())} | {float(dev[k].sum()):+.3f} |")
        lines.append(f"| all | {int(replaced.sum())} | {float(dev[replaced].sum()):+.3f} | 1.00 | {int((~replaced).sum())} | "
                     f"{float(dev[~replaced].sum()):+.3f} |")

        flat, rep = dev.flatten(), replaced.flatten()
        rd = flat[rep]
        order = rd.abs().argsort(descending=True)
        cum = rd.abs()[order].cumsum(0) / rd.abs().sum()
        half_count = int((cum < 0.5).sum()) + 1
        scale = float(rd.pow(2).sum().sqrt())
        lines += ["", f"- Half of the replaced writers' |deviation| mass sits in the top {half_count} of {len(rd)} "
                      f"({half_count / len(rd):.1%}); their net {float(rd[order[:half_count]].sum()):+.3f}, the rest "
                      f"{float(rd[order[half_count:]].sum()):+.3f}.",
                  f"- Net {float(rd.sum()):+.3f} against a random-sign scale of {scale:.3f} (sqrt of the sum of squares): "
                  f"{float(rd.sum()) / scale:+.1f} times. About 1 in size is what independent signs would give.",
                  "- Net deviation of replaced writers by layer: " + ", ".join(
                      f"{j}: {float(dev[j][replaced[j]].sum()):+.2f}" for j in upstream if abs(float(dev[j][replaced[j]].sum())) >= 0.05),
                  ""]
        top = order[:10].tolist()
        index = rep.nonzero()[:, 0]
        lines += ["Top 10 replaced writers by |deviation|:", "", "| writer | value (percentile) | median | deviation |",
                  "| --- | --- | ---: | ---: |"]
        for i in top:
            j, m = divmod(int(index[i]), a.shape[1])
            lines.append(f"| {j}.{m} | {float(a[j, m]):+.3f} (p{float(pct[j, m]):.1f}) | {float(median[j, m]):+.3f} | {float(dev[j, m]):+.3f} |")
        lines.append("")
    out = HERE / f"writer_spread_{stem}.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
