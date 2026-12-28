"""Every table and quoted number of the post, from the result files. CPU, seconds.

    uv run python scripts/post_tables.py

Writes post/numbers.md, in the order of the post. Each section names the result files it reads.
"""

from pathlib import Path
from typing import NamedTuple

from ranges import post
from ranges.post import BenchmarkRow, HeldoutScore, Solved

OUT = Path("post/numbers.md")
SNAPSHOT_EPOCH = 12
"""The 0.6B snapshot the post quotes: a kept share close to 8B's."""

GOODFIRE = ("GoodFire, Qwen3.6-35B-A3B", "p5/p95", "11.2%", "0.162", "+0.091")
"""Quoted from GoodFire's post (expert neurons only, 8.4M tokens of web text). Not measured here."""


def table(header: list[str], rows: list[list[str]]) -> str:
    aligns = ["---"] + ["---:"] * (len(header) - 1)
    lines = [header, aligns, *rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines) + "\n"


def share(value: float) -> str:
    return f"{100 * value:.1f}%"


def nats(value: float) -> str:
    return f"{value:.3f}"


def change(value: float) -> str:
    return f"{value:+.3f}"


def net_drop(intact: Solved, arm: Solved) -> str:
    """The drop in solved count as a share of the intact count. Problems the arm newly solves offset lost ones."""
    return f"{100 * (intact.solved - arm.solved) / intact.solved:.0f}%"


class Heldout:
    """The held-out scores the tables use, for both models."""

    def __init__(self):
        small = post.heldout(post.SMALL / "heldout" / "heldout.json")
        self.small_prose, self.small_python = small["wikitext"], small["python"]
        self.large_prose = post.legacy_heldout(post.LARGE / "heldout-wikitext" / "ablation.json")
        self.large_python = post.legacy_heldout(post.LARGE / "heldout-python" / "ablation.json")


def intro(scores: Heldout) -> str:
    small, large, arms = scores.small_prose, scores.large_prose, post.SMALL_ARMS
    rows = [
        list(GOODFIRE),
        ["Qwen3-0.6B", "p5/p95", *band_cells(small[arms.fixed])],
        ["Qwen3-8B", "p5/p95", *band_cells(large[post.LARGE_ARMS.fixed])],
        ["Qwen3-0.6B", "learned", *band_cells(small[arms.learned])],
        ["Qwen3-8B", "learned", *band_cells(large[post.LARGE_ARMS.learned])],
    ]
    positions = (small[arms.learned].positions, large[post.LARGE_ARMS.learned].positions)
    return (
        "## Intro table\n\nWikiText-2 validation. GoodFire's row is quoted from their post.\n\n"
        + table(["Model", "Band", "Kept", "KL", "Loss change"], rows)
        + f"\nPositions: {positions[0]:,} for 0.6B, {positions[1]:,} for 8B.\n"
    )


def band_cells(score: HeldoutScore) -> list[str]:
    return [share(score.kept_share), nats(score.kl), change(score.loss_change)]


def results(scores: Heldout) -> str:
    small_learned, large_learned = post.SMALL_ARMS.learned, post.LARGE_ARMS.learned
    rows = [
        [
            "Values kept, WikiText",
            share(scores.large_prose[large_learned].kept_share),
            share(scores.small_prose[small_learned].kept_share),
        ],
        ["KL from intact, WikiText", nats(scores.large_prose[large_learned].kl), nats(scores.small_prose[small_learned].kl)],
        [
            "KL from intact, held-out Python",
            nats(scores.large_python[large_learned].kl),
            nats(scores.small_python[small_learned].kl),
        ],
    ]
    python_positions = (scores.large_python[large_learned].positions, scores.small_python[small_learned].positions)
    snapshot = post.snapshot_heldout(post.SMALL / "heldout-snapshots" / "heldout.json", "wikitext")[SNAPSHOT_EPOCH]
    return (
        "## Results: the learned band on both models\n\n"
        + table(["", "Qwen3-8B", "Qwen3-0.6B"], rows)
        + f"\nPython positions: {python_positions[0]:,} for 8B, {python_positions[1]:,} for 0.6B. "
        "Both are CodeParrot excerpts from one file, but not the same excerpts: 8B read the first 8,000 tokens of an "
        "earlier copy, 0.6B reads 24,000 tokens built by `scripts/prepare_text.py`. "
        "The 8B training text had Python in it; the 0.6B training text had none.\n\n"
        f"0.6B snapshot at epoch {SNAPSHOT_EPOCH} of 30: kept {share(snapshot.kept_share)}, WikiText KL {nats(snapshot.kl)}.\n"
    )


class ByModel(NamedTuple):
    """One benchmark's solved counts per arm, for each model."""

    large: dict[str, Solved]
    small: dict[str, Solved]


def benchmark_counts() -> tuple[str, dict[str, ByModel]]:
    rows = post.MULTIPLE_CHOICE + post.WRITTEN
    small_arms, large_arms = post.SMALL_ARMS, post.LARGE_ARMS
    lines, solved = [], {}
    for row in rows:
        by_model = ByModel(post.solved(post.LARGE_BENCHMARKS, row), post.solved([post.SMALL / "benchmarks"], row))
        solved[row.label] = by_model
        if by_model.large["intact"].items != by_model.small["intact"].items:
            raise ValueError(f"{row.label}: 8B and 0.6B scored different numbers of items")
        lines.append(
            [row.label, f"{by_model.large['intact'].items:,}"]
            + [str(by_model.large[arm].solved) for arm in ("intact", large_arms.fixed, large_arms.learned)]
            + [str(by_model.small[arm].solved) for arm in ("intact", small_arms.fixed, small_arms.learned)]
        )
    header = ["", "Items", "8B intact", "8B p5/p95", "8B learned", "0.6B intact", "0.6B p5/p95", "0.6B learned"]
    return "## Benchmark counts, Qwen3-8B and Qwen3-0.6B\n\nProblems solved.\n\n" + table(header, lines), solved


def kept_fraction(counts: dict[str, Solved], learned: str) -> float:
    """The learned band's solved count over the intact model's."""
    return counts[learned].solved / counts["intact"].solved


def benchmark_bullets(solved: dict[str, ByModel]) -> str:
    """The claims under the benchmark figure. Drops are net: newly solved problems offset lost ones."""
    large, small = post.LARGE_ARMS.learned, post.SMALL_ARMS.learned
    choice = [solved[row.label] for row in post.MULTIPLE_CHOICE]
    worst_large = max(1 - kept_fraction(by.large, large) for by in choice)
    worst_small = max(1 - kept_fraction(by.small, small) for by in choice)
    better = all(kept_fraction(by.large, large) >= kept_fraction(by.small, small) for by in solved.values())
    gsm8k = solved["GSM8K"]
    return (
        "### Claims under the benchmark figure\n\n"
        f"- 8B keeps a larger share of the intact model's solved count than 0.6B on every benchmark: {better}.\n"
        f"- Multiple choice, largest net drop of the learned band: {100 * worst_large:.0f}% on 8B, "
        f"{100 * worst_small:.0f}% on 0.6B.\n"
        f"- GSM8K (strict), net drop in solved count: {net_drop(gsm8k.large['intact'], gsm8k.large[large])} on 8B, "
        f"{net_drop(gsm8k.small['intact'], gsm8k.small[small])} on 0.6B.\n"
    )


def attention_swap() -> str:
    """0.6B only: the 8B counts are in the figure. Baselines come from the swap run itself (eager attention).

    The post does not show this run, so the tables are still written while it is missing.
    """
    header = "## Attention swap, Qwen3-0.6B\n\n"
    if not post.SMALL_SWAP.exists():
        return header + f"Not run yet: `{post.SMALL_SWAP}` is missing.\n"
    lines = []
    for row in post.WRITTEN:
        by_arm = post.solved([post.SMALL_SWAP], row)
        lines.append(
            [row.label, str(by_arm["intact"].items)]
            + [str(by_arm[arm].solved) for arm in ("intact", post.SMALL_ARMS.learned, post.SMALL_SWAP_ARM)]
        )
    return (
        header
        + "Problems solved, every arm from the swap run (eager attention, half batches).\n\n"
        + table(["", "Items", "Intact", "Learned band", "Learned band + intact attention"], lines)
    )


def comparison(scores: Heldout) -> str:
    arms = post.SMALL_ARMS
    first_92 = post.solved([post.SMALL / "benchmarks"], post.HUMANEVAL_FIRST_92)
    top_k_run = post.solved([post.SMALL / "benchmarks-top-k"], post.HUMANEVAL_FIRST_92)
    if top_k_run["intact"] != first_92["intact"]:
        raise ValueError("The two HumanEval runs disagree on the intact model, so their arms are not comparable")
    first_92 |= top_k_run
    names = {
        arms.fixed: "Fixed p5/p95 band",
        "top-300 zero": "Top-300 neurons per token, zero fill",
        "top-300 median": "Top-300 neurons per token, median fill",
        post.TRAINED_MAP_ARM: "Top-300, zero fill, trained output map (Shabalin and Piotrowski)",
        arms.learned: "Learned band",
    }
    main_rows = [["Intact model", "100%", "0", "100%", "0", f"{first_92['intact'].percent:.1f}"]]
    for arm in (arms.fixed, "top-300 median", post.TRAINED_MAP_ARM, arms.learned):
        prose, python = scores.small_prose[arm], scores.small_python[arm]
        main_rows.append(
            [
                names[arm],
                share(prose.kept_share),
                nats(prose.kl),
                share(python.kept_share),
                nats(python.kl),
                f"{first_92[arm].percent:.1f}",
            ]
        )
    prose_positions, python_positions = scores.small_prose[arms.learned].positions, scores.small_python[arms.learned].positions
    full = ""
    for title, corpus in (
        (f"Held-out WikiText-2 validation ({prose_positions:,} positions)", scores.small_prose),
        (f"Held-out Python (CodeParrot, {python_positions:,} positions)", scores.small_python),
    ):
        full += f"\n{title}:\n\n" + table(
            ["", "Values kept", "KL divergence", "Next-token loss change"],
            [[names[arm], *band_cells(corpus[arm])] for arm in names],
        )
    return (
        "## Comparison with the trained map (Qwen3-0.6B)\n\n"
        + table(["", "Kept, prose", "KL, prose", "Kept, Python", "KL, Python", "HumanEval, first 92 problems"], main_rows)
        + "\n### Appendix: full held-out tables\n"
        + full
    )


def trained_map_counts() -> str:
    rows: list[BenchmarkRow] = post.MULTIPLE_CHOICE + post.WRITTEN + [post.HUMANEVAL_FIRST_92]
    arms = ("intact", post.SMALL_ARMS.fixed, post.SMALL_ARMS.learned, post.TRAINED_MAP_ARM)
    lines = []
    for row in rows:
        by_arm = post.solved([post.SMALL / "benchmarks"], row)
        lines.append([row.label, f"{by_arm['intact'].items:,}"] + [str(by_arm[arm].solved) for arm in arms])
    header = ["Benchmark", "Items", "Intact", "Fixed p5/p95", "Learned band", "Top-300 + trained map"]
    return "## Benchmark counts, learned band and trained map (Qwen3-0.6B)\n\nProblems solved on the same items.\n\n" + table(
        header, lines
    )


def main() -> None:
    scores = Heldout()
    counts, solved = benchmark_counts()
    sections = [
        "# Numbers of the post\n\nWritten by `scripts/post_tables.py`. Do not edit by hand.\n",
        intro(scores),
        results(scores),
        benchmark_bullets(solved),
        counts,
        attention_swap(),
        comparison(scores),
        trained_map_counts(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(sections))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
