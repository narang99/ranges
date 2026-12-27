"""Do training seeds learn the same band edges? Cumulative shares of edge spread across seeds, in neuron widths. CPU.

    uv run --with matplotlib python experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.py \
        --config experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.yaml

- Unit: each neuron's width, p95 - p5 from the poles file. The gradient window (eps) and the learning rate of the
  trainer are in the same unit, so 0.02 widths is the final window of the open-start recipe.
- Spread of one edge (low or high, separately): max - min over the seeds of a group, which is |A - B| for two seeds.
- Cumulative share: the share of edges with spread <= each cutoff.
- Control, distance from start: |edge - start edge| in widths, per seed. Edges that never move agree trivially, so a
  group's spread only means something next to how far its edges travelled. The start edges are read from each run's
  own `start_lo` / `start_hi` (the median for the open start, p10 / p90 for the fixed start).
- Continuity with the earlier seed test (`ranges.seed_agreement` on archived seeds 1-3): median sample SD of an edge,
  share of neurons with either edge's SD above `unstable_sd`, and Pearson over neurons of the edge offset from the
  median, per layer and edge, averaged over seed pairs.
- Neurons with zero p5-p95 width (9 of 86,016) are left out everywhere.
- Writes results.json, cumulative_shares.md and cumulative_spread.png into `output_dir`.
"""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from jaxtyping import Bool, Float
from pydantic import BaseModel, Field, model_validator
from safetensors.numpy import load_file

EDGES = {"low": ("lo", "start_lo"), "high": ("hi", "start_hi")}


class SeedReproducibilityConfig(BaseModel):
    poles: Path
    gradient_window: float = Field(gt=0)
    spread_cutoffs: list[float] = Field(min_length=1)
    unstable_sd: float = Field(gt=0)
    groups: dict[str, list[Path]]
    output_dir: Path

    @model_validator(mode="after")
    def check_groups(self) -> "SeedReproducibilityConfig":
        if any(len(paths) < 2 for paths in self.groups.values()):
            raise ValueError("Every group needs at least two seeds")
        return self


class Gate(BaseModel, arbitrary_types_allowed=True):
    """One trained run, edges already in widths from the median."""

    name: str  # the seed, read from the run folder name
    edge: dict[str, np.ndarray]  # low / high: [layer, neuron] offset from p50 in widths
    start: dict[str, np.ndarray]  # low / high: the run's start edge, same unit


def load_gate(path: Path, poles: dict[str, np.ndarray], width: Float[np.ndarray, "layer neuron"]) -> Gate:
    """Edges of one run as offsets from each neuron's median, in widths. Checks the run used the same medians."""
    run = load_file(path)
    if not (np.array_equal(run["layers"], poles["layers"]) and np.array_equal(run["replacement"], poles["p50"])):
        raise ValueError(f"{path}: layers or medians differ from the poles file")
    to_widths = lambda values: (values - poles["p50"]) / width  # noqa: E731
    return Gate(
        name=re.findall(r"seed(\d+)", str(path))[-1],
        edge={side: to_widths(run[key]) for side, (key, _) in EDGES.items()},
        start={side: to_widths(run[start_key]) for side, (_, start_key) in EDGES.items()},
    )


def cumulative_shares(values: Float[np.ndarray, " edge"], cutoffs: list[float]) -> list[float]:
    return [float((values <= cutoff).mean()) for cutoff in cutoffs]


def spread_row(label: str, side: str, values: np.ndarray, cutoffs: list[float]) -> dict:
    return dict(
        comparison=label,
        edge=side,
        edges=int(values.size),
        shares=cumulative_shares(values, cutoffs),
        median=float(np.median(values)),
    )


def seed_label(gates: list[Gate]) -> str:
    return "-".join(gate.name for gate in gates)


def pearson_by_layer(a: Float[np.ndarray, "layer neuron"], b: Float[np.ndarray, "layer neuron"],
                     keep: Bool[np.ndarray, "layer neuron"]) -> list[float]:
    return [float(np.corrcoef(a[row][keep[row]], b[row][keep[row]])[0, 1]) for row in range(a.shape[0])]


def continuity(gates: list[Gate], keep: np.ndarray, unstable_sd: float) -> dict:
    """The earlier seed-test statistics: median SD, unstable neuron share, mean pairwise Pearson."""
    sd = {side: np.stack([g.edge[side] for g in gates]).std(axis=0, ddof=1) for side in EDGES}
    unstable = np.maximum(sd["low"], sd["high"]) > unstable_sd
    pearson = {
        f"{seed_label([a, b])}": float(np.mean([pearson_by_layer(a.edge[s], b.edge[s], keep) for s in EDGES]))
        for a, b in combinations(gates, 2)
    }
    return dict(
        median_sd=float(np.median(np.concatenate([sd[s][keep] for s in EDGES]))),
        unstable_neuron_share=float(unstable[keep].mean()),
        mean_pairwise_pearson=float(np.mean(list(pearson.values()))),
        pearson_by_seed_pair=pearson,
    )


def markdown_table(rows: list[dict], cutoffs: list[float]) -> str:
    header = "| comparison | edge | " + " | ".join(f"<= {c:g}" for c in cutoffs) + " | median |"
    lines = [header, "| --- | --- | " + " | ".join("---:" for _ in cutoffs) + " | ---: |"]
    for row in rows:
        shares = " | ".join(f"{100 * s:.1f}%" for s in row["shares"])
        lines.append(f"| {row['comparison']} | {row['edge']} | {shares} | {row['median']:.3f} |")
    return "\n".join(lines)


def plot(curves: dict[str, dict], gradient_window: float, path: Path) -> None:
    """Cumulative share against spread, log x, one panel per edge. Solid: seed spread. Dashed: distance from start."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"open start": "#257de0", "fixed p10/p90 start": "#f47230"}
    grid = np.logspace(-4, np.log10(2), 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, side in zip(axes, EDGES):
        for (group, kind), values in curves[side].items():
            share = np.searchsorted(np.sort(values), grid, side="right") / values.size
            label = f"{group}: {'spread across seeds' if kind == 'spread' else 'distance from start'}"
            ax.plot(grid, 100 * share, color=colors[group], lw=2, ls="-" if kind == "spread" else "--", label=label)
        ax.axvline(gradient_window, color="#666666", lw=1, ls=":")
        ax.text(gradient_window * 1.08, 3, f"final window {gradient_window:g}", color="#666666", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, 100)
        ax.set_title(f"{side} edge", fontsize=11)
        ax.set_xlabel("spread in neuron widths (p95 - p5)")
        ax.grid(color="#e6e6e6", lw=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("share of edges within spread (%)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Qwen3-0.6B-Base band edges: do seeds agree?", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = SeedReproducibilityConfig(**yaml.safe_load(args.config.read_text()))
    poles = load_file(cfg.poles)
    raw_width = poles["p95"] - poles["p5"]
    keep = raw_width > 0
    width = np.where(keep, raw_width, 1.0)
    cutoffs = cfg.spread_cutoffs

    spread_rows, control_rows, results = [], [], {"groups": {}}
    curves: dict[str, dict] = {side: {} for side in EDGES}
    for group, paths in cfg.groups.items():
        gates = [load_gate(path, poles, width) for path in paths]
        subsets = [gates] + ([list(pair) for pair in combinations(gates, 2)] if len(gates) > 2 else [])
        for subset in subsets:
            for side in EDGES:
                stack = np.stack([g.edge[side] for g in subset])
                spread = (stack.max(axis=0) - stack.min(axis=0))[keep]
                spread_rows.append(spread_row(f"{group}, seeds {seed_label(subset)}", side, spread, cutoffs))
                if subset is gates:
                    curves[side][(group, "spread")] = spread
        for side in EDGES:
            moved = [np.abs(g.edge[side] - g.start[side])[keep] for g in gates]
            for gate, distance in zip(gates, moved):
                control_rows.append(spread_row(f"{group}, seed {seed_label([gate])}: distance from start", side,
                                               distance, cutoffs))
            curves[side][(group, "distance")] = np.concatenate(moved)
        results["groups"][group] = dict(runs=[str(p) for p in paths], **continuity(gates, keep, cfg.unstable_sd))

    results.update(cutoffs=cutoffs, zero_width_neurons=int((~keep).sum()), spread=spread_rows, distance=control_rows)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    table = (
        "## Spread across seeds (share of edges within each spread, in widths)\n\n"
        + markdown_table(spread_rows, cutoffs)
        + "\n\n## Control: distance of each edge from its start\n\n"
        + markdown_table(control_rows, cutoffs)
        + "\n"
    )
    (cfg.output_dir / "cumulative_shares.md").write_text(table)
    plot(curves, cfg.gradient_window, cfg.output_dir / "cumulative_spread.png")
    print(table)
    print(json.dumps({g: {k: v for k, v in r.items() if k != "runs"} for g, r in results["groups"].items()}, indent=1))


if __name__ == "__main__":
    main()
