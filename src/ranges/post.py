"""The numbers of the LessWrong post, read from the result files of the runs.

`scripts/post_tables.py` and `scripts/post_figures.py` turn these into the post's tables and figures. Nothing here runs a
model: every number comes from a JSON file under `experiments/`.

- Qwen3-0.6B results are produced by the configs in `experiments/open-start`, `experiments/trained-map` and
  `experiments/attention-swap`.
- Qwen3-8B results were produced on the branch `qwen3-8b-gates` and copied to `experiments/qwen3-8b/results`. Their
  files use that branch's arm names and, for held-out text, its older `ablation.json` format.
"""

import json
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

SMALL = Path("experiments/open-start/results")
SMALL_SWAP = Path("experiments/attention-swap/results/attention-swap")
LARGE = Path("experiments/qwen3-8b/results")


class BenchmarkRow(NamedTuple):
    """One row of a benchmark figure or table."""

    label: str
    benchmark: str
    """The benchmark's name in the result files, e.g. `arc_easy`."""
    metric: str


MULTIPLE_CHOICE = [
    BenchmarkRow("ARC easy", "arc_easy", "acc"),
    BenchmarkRow("ARC challenge", "arc_challenge", "acc"),
    BenchmarkRow("WinoGrande", "winogrande", "acc"),
    BenchmarkRow("HellaSwag", "hellaswag", "acc"),
    BenchmarkRow("MMLU", "mmlu", "acc"),
]
WRITTEN = [
    BenchmarkRow("GSM8K", "gsm8k", "strict"),
    BenchmarkRow("MATH-500", "math500", "correct"),
    BenchmarkRow("MBPP+", "mbpp_plus", "plus"),
    BenchmarkRow("CRUXEval", "cruxeval_output", "correct"),
    BenchmarkRow("HumanEval+", "humaneval_plus", "plus"),
]
HUMANEVAL_FIRST_92 = BenchmarkRow("HumanEval, first 92", "humaneval", "pass")
SWAP_ROWS = [row._replace(metric="flexible") if row.benchmark == "gsm8k" else row for row in WRITTEN]
"""The 8B swap run scored GSM8K with the flexible match only, so its figure uses flexible for every marker."""


class Arms(NamedTuple):
    """The arm names of one model's result files."""

    fixed: str
    learned: str


SMALL_ARMS = Arms(fixed="p5/p95", learned="learned band")
LARGE_ARMS = Arms(fixed="p5/p95", learned="open two-threshold")
TRAINED_MAP_ARM = "trained map"
SMALL_SWAP_ARM = "learned band with intact patterns"


class Solved(NamedTuple):
    solved: int
    items: int

    @property
    def percent(self) -> float:
        return 100 * self.solved / self.items


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. The README of its experiment names the command that writes it.")
    return json.loads(path.read_text())


def solved_by_arm(path: Path, metric: str) -> dict[str, Solved]:
    """Arm to problems solved, from an items file. A file of one arm (no arm names) gives the key `""`."""
    content = read_json(path)
    by_arm = {"": content} if "metrics" in content else content
    return {arm: Solved(sum(scores["metrics"][metric]), len(scores["metrics"][metric])) for arm, scores in by_arm.items()}


def find_items(folders: list[Path], benchmark: str) -> Path:
    """The items file of `benchmark` in the first folder that has one. 8B results are spread over three folders."""
    for folder in folders:
        if (path := folder / f"{benchmark}_items.json").exists():
            return path
    raise FileNotFoundError(f"No {benchmark}_items.json in {[str(folder) for folder in folders]}")


def solved(folders: list[Path], row: BenchmarkRow) -> dict[str, Solved]:
    return solved_by_arm(find_items(folders, row.benchmark), row.metric)


LARGE_BENCHMARKS = [LARGE / "benchmarks", LARGE / "benchmarks-code", LARGE / "benchmarks-math"]


class HeldoutScore(BaseModel):
    positions: int
    kept_share: float
    kl: float
    loss_change: float


def heldout(path: Path) -> dict[str, dict[str, HeldoutScore]]:
    """Corpus to arm to score, from a `scripts/heldout.py` result."""
    scores = read_json(path)["scores"]
    return {corpus: {arm: HeldoutScore(**score) for arm, score in by_arm.items()} for corpus, by_arm in scores.items()}


def legacy_heldout(path: Path) -> dict[str, HeldoutScore]:
    """Arm to score, from an `ablation.json` of the 8B branch (one corpus per file)."""
    return {
        arm["name"]: HeldoutScore(
            positions=arm["positions"],
            kept_share=arm["active_share"],
            kl=arm["kl_per_position"],
            loss_change=arm["loss_change"],
        )
        for arm in read_json(path)["ablations"]
    }


def snapshot_heldout(path: Path, corpus: str) -> dict[int, HeldoutScore]:
    """Epoch to score of one corpus, from a held-out run over training snapshots (arms `epoch <N>`)."""
    return {int(arm.split()[1]): score for arm, score in heldout(path)[corpus].items()}
