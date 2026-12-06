"""Every learned threshold of every run as exact percentiles, in two tables for later analysis. No GPU.

    uv run python experiments/multi-interval-thresholds/neuron_table.py \
        --grid runs/qwen3-poles-grid/percentiles.safetensors \
        --run "pairs seed 0=runs/qwen3-pairs-seed0-init0/thresholds.safetensors" ... \
        --out runs/analysis

- `neurons.parquet`: one row per run, layer, and neuron. Tail cutoffs `lo_pct` and `hi_pct`, the same in band units
  (`lo_band`, `hi_band`: 0 at the calibration p5, 1 at p95), and the count of kept ranges inside the band.
- `ranges.parquet`: one row per kept range inside the band, after merging pairs that overlap or touch. Its edges and
  width as percentiles and in band units, and whether it touches a tail (`gap_to_lo_band`, `gap_to_hi_band` of 0).
  Hairline gaps are left unmerged here, so filter or merge by `gap_to_previous_band` as an analysis needs.
- Percentiles come from the calibration grid (`scripts/poles.py`, WikiText-2 train), interpolated linearly between
  0.5-point grid levels.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

from ranges.intervals import disjoint_ranges, percentile_from_grid


def run_tables(name: str, run: dict[str, torch.Tensor], levels, grid, grid_layers: list[int]):
    neuron_rows, range_rows = [], []
    for row, layer in enumerate(run["layers"].tolist()):
        curve = grid[:, grid_layers.index(layer)]  # [level, neuron]
        p5, p95 = curve[levels.tolist().index(5.0)], curve[levels.tolist().index(95.0)]
        width = (p95 - p5).clamp(min=1e-6)
        lo, hi = run["lo"][row].float(), run["hi"][row].float()
        lo_pct, hi_pct = percentile_from_grid(levels, curve, torch.stack([lo, hi]))
        has_pairs = "pair_lo" in run
        pairs_lo = run["pair_lo"][:, row].T.tolist() if has_pairs else [[] for _ in lo]
        pairs_hi = run["pair_hi"][:, row].T.tolist() if has_pairs else [[] for _ in lo]
        for neuron in range(len(lo)):
            band = lambda v: (v - float(p5[neuron])) / float(width[neuron])  # noqa: E731
            kept = disjoint_ranges(float(lo[neuron]), float(hi[neuron]), list(zip(pairs_lo[neuron], pairs_hi[neuron])))
            neuron_rows.append(
                (name, layer, neuron, float(lo_pct[neuron]), float(hi_pct[neuron]), band(float(lo[neuron])),
                 band(float(hi[neuron])), len(kept))
            )
            if not kept:
                continue
            edges = torch.tensor([[v for pair in kept for v in pair]]).T.expand(-1, 1)
            edge_pct = percentile_from_grid(levels, curve[:, neuron : neuron + 1], edges).flatten().tolist()
            previous_end = band(float(lo[neuron]))
            for k, (a, b) in enumerate(kept):
                a_band, b_band = band(a), band(b)
                range_rows.append(
                    (name, layer, neuron, k, edge_pct[2 * k], edge_pct[2 * k + 1], edge_pct[2 * k + 1] - edge_pct[2 * k],
                     a_band, b_band, b_band - a_band, a_band - previous_end, a_band - band(float(lo[neuron])),
                     band(float(hi[neuron])) - b_band)
                )
                previous_end = b_band
    neurons = pd.DataFrame(neuron_rows, columns=["run", "layer", "neuron", "lo_pct", "hi_pct", "lo_band", "hi_band", "ranges"])
    ranges = pd.DataFrame(
        range_rows,
        columns=["run", "layer", "neuron", "index", "lo_pct", "hi_pct", "width_pct", "lo_band", "hi_band", "width_band",
                 "gap_to_previous_band", "gap_to_lo_band", "gap_to_hi_band"],
    )
    return neurons, ranges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="name=path to a thresholds file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    grid_file = load_file(str(args.grid))
    levels, grid, grid_layers = grid_file["levels"].float(), grid_file["values"].float(), grid_file["layers"].tolist()
    tables = [run_tables(name, load_file(path), levels, grid, grid_layers) for name, path in (r.split("=", 1) for r in args.run)]
    args.out.mkdir(parents=True, exist_ok=True)
    neurons = pd.concat([t[0] for t in tables], ignore_index=True)
    ranges = pd.concat([t[1] for t in tables], ignore_index=True)
    neurons.to_parquet(args.out / "neurons.parquet")
    ranges.to_parquet(args.out / "ranges.parquet")
    print(f"[saved] {args.out}: {len(neurons)} neuron rows, {len(ranges)} range rows")
    for run, group in ranges.groupby("run"):
        widths = group["width_pct"].quantile([0.5, 0.9, 0.99]).round(3).tolist()
        print(f"  {run}: {len(group)} ranges, width in percentile points p50/p90/p99 {widths}")


if __name__ == "__main__":
    main()
