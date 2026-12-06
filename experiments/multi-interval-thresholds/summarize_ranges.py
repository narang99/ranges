"""Summaries of the exact-percentile tables from `neuron_table.py`. No GPU.

    uv run python experiments/multi-interval-thresholds/summarize_ranges.py --tables runs/analysis \
        --first "pairs seed 0" --second "pairs seed 1"

- Ranges are merged across gaps under `--gap` percentile points, and a range within `--gap` of a tail joins the tail.
- Where ranges sit: counts by center percentile.
- Width: band units against percentile points.
- Seed agreement by width: for each range of the first run, the best percentile-overlap Jaccard with any range of the
  second run on the same neuron.
- Tails: where `lo` and `hi` sit, per run.
"""

import argparse
from pathlib import Path

import pandas as pd

WIDTH_BINS = [0.1, 0.5, 1, 2, 5, 100]
CENTER_BINS = [0, 5, 10, 20, 40, 60, 80, 90, 95, 100]


def merged(ranges: pd.DataFrame, neurons: pd.DataFrame, gap: float) -> pd.DataFrame:
    """Merge ranges whose percentile gap is under `gap`, and drop those within `gap` of a tail."""
    tails = neurons.set_index(["run", "layer", "neuron"])[["lo_pct", "hi_pct"]]
    rows = []
    for (run, layer, neuron), group in ranges.sort_values("lo_pct").groupby(["run", "layer", "neuron"], sort=False):
        lo_pct, hi_pct = tails.loc[(run, layer, neuron)]
        current = None
        for a, b in zip(group["lo_pct"], group["hi_pct"]):
            if current and a - current[1] < gap:
                current[1] = max(current[1], b)
            else:
                if current:
                    rows.append((run, layer, neuron, *current))
                current = [a, b]
        rows.append((run, layer, neuron, *current))
    out = pd.DataFrame(rows, columns=["run", "layer", "neuron", "lo_pct", "hi_pct"])
    out = out.merge(neurons[["run", "layer", "neuron", "lo_pct", "hi_pct"]].rename(columns={"lo_pct": "tail_lo", "hi_pct": "tail_hi"}))
    out = out[(out.lo_pct - out.tail_lo >= gap) & (out.tail_hi - out.hi_pct >= gap)]
    out["width"] = out.hi_pct - out.lo_pct
    out["center"] = (out.lo_pct + out.hi_pct) / 2
    return out


def best_overlap(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    by_neuron = {key: list(zip(g.lo_pct, g.hi_pct)) for key, g in second.groupby(["layer", "neuron"])}
    scores = []
    for layer, neuron, a, b in zip(first.layer, first.neuron, first.lo_pct, first.hi_pct):
        best = 0.0
        for c, d in by_neuron.get((layer, neuron), []):
            inter = max(0.0, min(b, d) - max(a, c))
            union = (b - a) + (d - c) - inter
            best = max(best, inter / union if union > 0 else 0.0)
        scores.append(best)
    return pd.Series(scores, index=first.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--gap", type=float, default=0.25, help="percentile points")
    args = parser.parse_args()
    neurons = pd.read_parquet(args.tables / "neurons.parquet")
    ranges = pd.read_parquet(args.tables / "ranges.parquet")

    print("Tails (percentile of lo and hi), median [p10, p90]:")
    for run, g in neurons.groupby("run"):
        lo, hi = g.lo_pct.quantile([0.5, 0.1, 0.9]).round(2).tolist(), g.hi_pct.quantile([0.5, 0.1, 0.9]).round(2).tolist()
        print(f"  {run}: lo {lo[0]} [{lo[1]}, {lo[2]}], hi {hi[0]} [{hi[1]}, {hi[2]}]")

    pairs_runs = [run for run in ranges.run.unique()]
    kept = merged(ranges[ranges.run.isin(pairs_runs)], neurons, args.gap)
    print(f"\nRanges after merging gaps under {args.gap} percentile points and folding tail-adjacent ones:")
    for run, g in kept.groupby("run"):
        counts = g.groupby(["layer", "neuron"]).size()
        wide = g[g.width >= 1].groupby(["layer", "neuron"]).size()
        print(f"  {run}: {len(g)} ranges on {len(counts)} neurons; 2+ ranges {int((counts >= 2).sum())};"
              f" ranges >= 1 point wide {int((g.width >= 1).sum())} on {len(wide)} neurons, 2+ such {int((wide >= 2).sum())}")

    first = kept[kept.run == args.first]
    print(f"\n{args.first}: where ranges >= 0.5 points wide sit (center percentile):")
    wide = first[first.width >= 0.5]
    print("  " + ", ".join(f"p{a}-{b}: {n}" for (a, b), n in zip(zip(CENTER_BINS, CENTER_BINS[1:]), pd.cut(wide.center, CENTER_BINS).value_counts(sort=False))))

    print(f"\nWidth of {args.first}'s raw ranges: band units vs percentile points (median by band-width bin):")
    raw = ranges[ranges.run == args.first]
    for lo_w, hi_w in [(0.005, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 9)]:
        sel = raw[(raw.width_band >= lo_w) & (raw.width_band < hi_w)]
        print(f"  {lo_w}-{hi_w} band widths: {len(sel)} ranges, median {sel.width_pct.median():.2f} points [p10 {sel.width_pct.quantile(0.1):.2f}, p90 {sel.width_pct.quantile(0.9):.2f}]")

    second = kept[kept.run == args.second]
    first = first.assign(overlap=best_overlap(first, second))
    print(f"\nSeed agreement by width ({args.first} ranges matched in {args.second}):")
    for lo_w, hi_w in zip(WIDTH_BINS, WIDTH_BINS[1:]):
        sel = first[(first.width >= lo_w) & (first.width < hi_w)]
        if len(sel):
            print(f"  {lo_w}-{hi_w} points: {len(sel)} ranges, found {(sel.overlap > 0).mean():.3f}, median overlap Jaccard {sel.overlap.median():.3f}")


if __name__ == "__main__":
    main()
