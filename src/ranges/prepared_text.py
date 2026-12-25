"""Text files that have to be built before a run, because streaming the source as is would bias the sample.

- IMDB reviews: the splits are sorted by label, and streaming shuffles a small buffer only. A streamed slice would hold
  one class. So these files are shuffled and balanced by label.
- Python: excerpts of CodeParrot's cleaned GitHub files, without text that also appears in HumanEval.
  - One excerpt per file from a random line, so the text covers many files and few license headers.
  - One file per repository.
"""

import json
import random
import re
from collections.abc import Iterator
from pathlib import Path

from datasets import load_dataset

PYTHON_SOURCE = "codeparrot/codeparrot-clean-valid"
PYTHON_REVISION = "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd"
PYTHON_SHARD = "file-000000000054.json.gz"
EXCERPT_CHARACTERS = 1500
SHORTEST_FILE = 500
SHARED_WORDS = 10
"""A file that shares a run of this many words with HumanEval is dropped."""


def write_texts(texts: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    print(f"[saved] {path}: {len(texts)} texts")


def balanced_imdb_reviews(split: str, per_class: int, seed: int) -> list[str]:
    reviews = load_dataset("stanfordnlp/imdb", split=split)
    rng = random.Random(seed)
    picked = []
    for label in (0, 1):
        picked += rng.sample([review["text"] for review in reviews if review["label"] == label], per_class)
    rng.shuffle(picked)
    return [text.replace("<br /><br />", "\n").replace("<br />", "\n") for text in picked]


def word_runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + SHARED_WORDS]) for i in range(len(words) - SHARED_WORDS + 1)}


def humaneval_word_runs() -> set[tuple[str, ...]]:
    problems = load_dataset("openai/openai_humaneval", split="test")
    return set().union(*(word_runs(problem["prompt"] + problem["canonical_solution"]) for problem in problems))


def overlaps_humaneval(row: dict, benchmark_runs: set[tuple[str, ...]]) -> bool:
    everything = (row["repo_name"] + row["path"] + row["content"]).lower()
    return bool(re.search("human_?eval", everything)) or not benchmark_runs.isdisjoint(word_runs(row["content"]))


def random_excerpt(text: str, rng: random.Random) -> str:
    """`EXCERPT_CHARACTERS` from the start of a random line."""
    line_starts = [match.end() for match in re.finditer("\n", text)]
    starts = [0] + [start for start in line_starts if start + EXCERPT_CHARACTERS <= len(text)]
    start = rng.choice(starts)
    return text[start : start + EXCERPT_CHARACTERS]


def python_excerpts(seed: int) -> Iterator[str]:
    benchmark_runs = humaneval_word_runs()
    rng = random.Random(seed)
    used_repositories: set[str] = set()
    rows = load_dataset(PYTHON_SOURCE, revision=PYTHON_REVISION, data_files=PYTHON_SHARD, split="train", streaming=True).shuffle(
        seed=seed, buffer_size=2000
    )
    for row in rows:
        too_short = len(row["content"]) < SHORTEST_FILE
        if row["repo_name"] in used_repositories or too_short or overlaps_humaneval(row, benchmark_runs):
            continue
        used_repositories.add(row["repo_name"])
        yield random_excerpt(row["content"], rng)
