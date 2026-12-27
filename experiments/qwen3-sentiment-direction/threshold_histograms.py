"""Layer-wise histograms of the learned band edges of the open-start gate.

Each learned edge (lo, hi) is placed on two scales:

- percentile: the level of the edge in that neuron's own activation distribution, read off the
  0.5-point percentile grid of `runs/qwen3-0.6b-poles` (24,000 WikiText-2 train tokens) by linear
  interpolation. Edges outside the grid clip to 0 or 100.
- width: (edge - p50) / (p95 - p5), the edge's distance from the median in p5-to-p95 widths, the unit the
  gradient window uses. Clipped to [-1.5, 1.5]. The 9 neurons with zero p5-to-p95 width (8 in layer 27,
  1 in layer 26) are left out of this scale only.

Writes two JSON files of the form {rows, meta} under runs/threshold-histograms/:
- edge_histograms.json: one row per (layer, edge, scale, bin) with the neuron count.
- edge_summary.json: per layer and for all layers, the median low and high percentile and the mean
  replaced band (hi percentile - lo percentile).

Usage: uv run python experiments/qwen3-sentiment-direction/threshold_histograms.py
Another model: pass --gate, --grid, --poles and --out (e.g. the Qwen3-8B run, see qwen3-8b-mlp-open-w4-seed0/README.md).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from jaxtyping import Float
from safetensors.numpy import load_file

GATE_RUN = Path("runs/qwen3-0.6b-mlp-open-w4-seed0/thresholds.safetensors")
PERCENTILE_GRID = Path("runs/qwen3-0.6b-poles/percentiles.safetensors")
POLES = Path("runs/qwen3-0.6b-poles/thresholds.safetensors")
OUT_DIR = Path("runs/threshold-histograms")
WIDTH_LIMIT = 1.5


def edges_as_percentiles(
    edges: Float[np.ndarray, "layer neuron"],
    grid_values: Float[np.ndarray, "level layer neuron"],
    grid_levels: Float[np.ndarray, " level"],
) -> Float[np.ndarray, "layer neuron"]:
    """Percentile level of each edge within its own neuron's calibration distribution."""
    levels = np.empty_like(edges)
    for layer in range(edges.shape[0]):
        for neuron in range(edges.shape[1]):
            levels[layer, neuron] = np.interp(edges[layer, neuron], grid_values[:, layer, neuron], grid_levels)
    return levels


def histogram_rows(layer: int, edge: str, scale: str, values: np.ndarray, bins: np.ndarray) -> list[dict]:
    counts = np.histogram(values, bins)[0]
    return [
        dict(layer=layer, edge=edge, scale=scale, bin_start=round(float(a), 3), bin_end=round(float(b), 3), neurons=int(c))
        for a, b, c in zip(bins[:-1], bins[1:], counts)
    ]


def summary_row(layer: str | int, lo_pct: np.ndarray, hi_pct: np.ndarray) -> dict:
    return dict(
        layer=str(layer),
        median_low_pct=round(float(np.median(lo_pct)), 2),
        median_high_pct=round(float(np.median(hi_pct)), 2),
        mean_replaced_pct=round(float(np.mean(hi_pct - lo_pct)), 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", type=Path, default=GATE_RUN)
    parser.add_argument("--grid", type=Path, default=PERCENTILE_GRID)
    parser.add_argument("--poles", type=Path, default=POLES)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    gate_path, grid_path, poles_path, out_dir = args.gate, args.grid, args.poles, args.out
    gate, grid, poles = load_file(gate_path), load_file(grid_path), load_file(poles_path)
    assert (gate["layers"] == grid["layers"]).all()
    lo_pct = edges_as_percentiles(gate["lo"], grid["values"], grid["levels"])
    hi_pct = edges_as_percentiles(gate["hi"], grid["values"], grid["levels"])

    width = poles["p95"] - poles["p5"]
    has_width = width > 0
    safe_width = np.where(has_width, width, 1.0)
    lo_w = np.clip((gate["lo"] - poles["p50"]) / safe_width, -WIDTH_LIMIT, WIDTH_LIMIT)
    hi_w = np.clip((gate["hi"] - poles["p50"]) / safe_width, -WIDTH_LIMIT, WIDTH_LIMIT)

    pct_bins = np.arange(0, 101, 1.0)
    width_bins = np.linspace(-WIDTH_LIMIT, WIDTH_LIMIT, 61)
    hist_rows, summary_rows = [], []
    for index, layer in enumerate(gate["layers"].tolist()):
        keep = has_width[index]
        hist_rows += histogram_rows(layer, "low", "percentile", lo_pct[index], pct_bins)
        hist_rows += histogram_rows(layer, "high", "percentile", hi_pct[index], pct_bins)
        hist_rows += histogram_rows(layer, "low", "width", lo_w[index][keep], width_bins)
        hist_rows += histogram_rows(layer, "high", "width", hi_w[index][keep], width_bins)
        summary_rows.append(summary_row(layer, lo_pct[index], hi_pct[index]))
    summary_rows.append(summary_row("all", lo_pct, hi_pct))

    code = Path(__file__).read_text()
    meta = [
        dict(label=Path(__file__).name, value=code, type="code", lang="python"),
        dict(label="Gate", value=str(gate_path)),
        dict(label="Percentile grid", value=f"{grid_path}, {poles_path}"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_histograms.json").write_text(json.dumps(dict(rows=hist_rows, meta=meta)))
    (out_dir / "edge_summary.json").write_text(json.dumps(dict(rows=summary_rows, meta=meta)))
    print(json.dumps(summary_rows[-1]), len(hist_rows), "histogram rows")


if __name__ == "__main__":
    main()
