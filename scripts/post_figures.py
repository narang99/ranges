"""The three benchmark figures of the post, from the result files. CPU, seconds.

    uv run python scripts/post_figures.py

Writes to post/figures/:
- `benchmarks_solved.png`: share of problems solved, Qwen3-8B and Qwen3-0.6B, for intact, p5/p95 and the learned band;
- `attention_swap_8b.png`: Qwen3-8B written answers, with the learned band borrowing the intact attention patterns;
- `trained_map.png`: Qwen3-0.6B, the learned band against the trained map (Shabalin and Piotrowski).

Display choices, the same in every figure:
- Intact is a thin green vertical line. Every other arm is a dot of one size. The grey bar spans all markers of a row.
- When two dots fall on the same spot, the one drawn later hides the other. The README of `post/` lists these.
- The x axis is the share of items solved, 0 to 100%, so benchmarks of different sizes share one axis.
"""

from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from ranges import post  # noqa: E402
from ranges.post import BenchmarkRow, Solved  # noqa: E402

OUT = Path("post/figures")
INTACT, FIXED, LEARNED, SWAP, MAP = "#008a17", "#f47230", "#257de0", "#6a4ce2", "#ee7fac"
GRID, BAR, NOTE = "#eeeeee", "#cccccc", "#666666"


class Marker(NamedTuple):
    label: str
    color: str
    values: list[Solved | None]
    """One per row. None: not run, shown as a note."""


def dumbbell(ax: Axes, labels: list[str], intact: list[Solved], markers: list[Marker], divider: int | None) -> None:
    """`divider`: the number of multiple-choice rows at the top, separated from written answers by a dashed line."""
    ys = list(range(len(labels)))[::-1]
    for index, y in enumerate(ys):
        present = [marker.values[index].percent for marker in markers if marker.values[index] is not None]
        shares = [intact[index].percent, *present]
        ax.plot([min(shares), max(shares)], [y, y], color=BAR, lw=2, zorder=1)
        for order, marker in enumerate(markers):
            value = marker.values[index]
            if value is None:
                ax.text(intact[index].percent + 3, y, f"{marker.label}: not run", fontsize=8, color=NOTE, va="center")
            else:
                ax.scatter([value.percent], [y], s=56, color=marker.color, zorder=3 + order, edgecolor="white", linewidth=1.5)
        ax.plot([intact[index].percent] * 2, [y - 0.28, y + 0.28], color=INTACT, lw=2.5, solid_capstyle="round", zorder=9)
    if divider is not None:
        line = len(labels) - divider - 0.5
        ax.axhline(line, color="#dddddd", lw=1, ls="--")
        ax.text(0, line + 0.12, "multiple choice above, written answers below", fontsize=8, color=NOTE, va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, max(ys) + 0.6)
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def legend(fig, markers: list[Marker], columns: int) -> None:
    intact = plt.Line2D([], [], marker="|", ls="", color=INTACT, markersize=14, markeredgewidth=2.5, label="Intact")
    dots = [plt.Line2D([], [], marker="o", ls="", color=m.color, markersize=8, label=m.label) for m in markers]
    fig.legend(handles=[intact, *dots], loc="upper center", ncol=columns, frameon=False, bbox_to_anchor=(0.5, 1.0))


def counts(folders: list[Path], rows: list[BenchmarkRow], arm: str) -> list[Solved]:
    return [post.solved(folders, row)[arm] for row in rows]


def benchmarks_solved() -> Path:
    rows = post.MULTIPLE_CHOICE + post.WRITTEN
    models = {
        "Qwen3-8B": (post.LARGE_BENCHMARKS, post.LARGE_ARMS),
        "Qwen3-0.6B": ([post.SMALL / "benchmarks"], post.SMALL_ARMS),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, (title, (folders, arms)) in zip(axes, models.items(), strict=True):
        markers = [
            Marker("Fixed p5/p95 band", FIXED, counts(folders, rows, arms.fixed)),
            Marker("Learned band", LEARNED, counts(folders, rows, arms.learned)),
        ]
        dumbbell(ax, [row.label for row in rows], counts(folders, rows, "intact"), markers, len(post.MULTIPLE_CHOICE))
        ax.set_title(title, fontsize=12, color="#191919")
        ax.set_xlabel("Problems solved", color=NOTE)
    legend(fig, markers, 3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "benchmarks_solved.png")


def attention_swap_8b() -> Path:
    """Mixed baselines, as in the post:
    - intact and p5/p95 come from the benchmark runs, and so does the learned band except on GSM8K;
    - the learned band's GSM8K count comes from the swap run's own plain run (eager attention, its own batch size);
    - GSM8K uses the flexible score for every marker, because the swap run scored only that.
    """
    rows, folders, arms = post.SWAP_ROWS, post.LARGE_BENCHMARKS, post.LARGE_ARMS
    swap_folder = post.LARGE / "attention-swap"
    learned = counts(folders, rows, arms.learned)
    learned[0] = post.solved_by_arm(swap_folder / "gsm8k_gated.json", "flexible")[""]
    swapped = [post.solved_by_arm(swap_folder / f"{row.benchmark}_gated_intact_patterns.json", row.metric)[""] for row in rows]
    markers = [
        Marker("Fixed p5/p95 band", FIXED, counts(folders, rows, arms.fixed)),
        Marker("Learned band", LEARNED, learned),
        Marker("Learned band + intact attention", SWAP, swapped),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    dumbbell(ax, [row.label for row in rows], counts(folders, rows, "intact"), markers, None)
    ax.set_xlabel("Problems solved, Qwen3-8B", color=NOTE)
    legend(fig, markers, 2)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return save(fig, "attention_swap_8b.png")


def trained_map() -> Path:
    rows = post.MULTIPLE_CHOICE + post.WRITTEN + [post.HUMANEVAL_FIRST_92]
    folders, arms = [post.SMALL / "benchmarks"], post.SMALL_ARMS
    markers = [
        Marker("Fixed p5/p95 band", FIXED, counts(folders, rows, arms.fixed)),
        Marker("Learned band", LEARNED, counts(folders, rows, arms.learned)),
        Marker("Top-300 + trained map", MAP, counts(folders, rows, post.TRAINED_MAP_ARM)),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    dumbbell(ax, [row.label for row in rows], counts(folders, rows, "intact"), markers, len(post.MULTIPLE_CHOICE))
    ax.set_xlabel("Problems solved, Qwen3-0.6B", color=NOTE)
    legend(fig, markers, 2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return save(fig, "trained_map.png")


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


def main() -> None:
    attention_swap_8b()
    benchmarks_solved()
    trained_map()


if __name__ == "__main__":
    main()
