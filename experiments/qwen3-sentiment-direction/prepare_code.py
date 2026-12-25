"""Python text for threshold training and held-out KL, from CodeParrot's cleaned GitHub files. CPU.

    python experiments/qwen3-sentiment-direction/prepare_code.py

- Train: the first shard of `codeparrot/codeparrot-clean-train`. Held out: `codeparrot/codeparrot-clean-valid`.
- One excerpt per file, up to EXCERPT_CHARS long, from a random line. So the text covers many files, and few license headers.
- Keeps HumanEval out. A file is dropped if its path or text contains "humaneval" or "human_eval", or if it shares any run
  of SHARED_WORDS words with a HumanEval prompt or reference solution.
- A repo in the held-out set is never used for training, and each repo gives one file.
- Writes `runs/qwen3-0.6b-code-text/{python_train,python_valid}.jsonl` (`text`, `repo`, `path`) and prints what was dropped.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

OUT = Path("runs/qwen3-0.6b-code-text")
SEED = 0
EXCERPT_CHARS = 1500
SHARED_WORDS = 10
SOURCES = {
    "valid": ("codeparrot/codeparrot-clean-valid", "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd", "file-000000000054.json.gz", 150),
    "train": ("codeparrot/codeparrot-clean-train", "3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4", "file-000000000001.json.gz", 400),
}


def word_runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + SHARED_WORDS]) for i in range(len(words) - SHARED_WORDS + 1)}


def humaneval_runs() -> set[tuple[str, ...]]:
    problems = load_dataset("openai/openai_humaneval", split="test")
    return set().union(*(word_runs(p["prompt"] + p["canonical_solution"]) for p in problems))


def excerpt(text: str, rng: random.Random) -> str:
    starts = [0] + [m.end() for m in re.finditer("\n", text) if m.end() + EXCERPT_CHARS <= len(text)]
    return text[(start := rng.choice(starts)) : start + EXCERPT_CHARS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark = humaneval_runs()
    used_repos: set[str] = set()
    for split, (path, revision, file, n_files) in SOURCES.items():
        rng = random.Random(SEED)
        rows = load_dataset(path, revision=revision, data_files=file, split="train", streaming=True).shuffle(seed=SEED, buffer_size=2000)
        dropped, kept = Counter(), []
        for row in rows:
            text = row["content"]
            if row["repo_name"] in used_repos:
                dropped["repo already used"] += 1
            elif re.search("human_?eval", (row["repo_name"] + row["path"] + text).lower()):
                dropped["names HumanEval"] += 1
            elif word_runs(text) & benchmark:
                dropped["shares text with HumanEval"] += 1
            elif len(text) < 500:
                dropped["short"] += 1
            else:
                used_repos.add(row["repo_name"])
                kept.append({"text": excerpt(text, rng), "repo": row["repo_name"], "path": row["path"]})
            if len(kept) == n_files:
                break
        (OUT / f"python_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        print(f"[saved] python_{split}.jsonl: {len(kept)} files, dropped {dict(dropped)}")


if __name__ == "__main__":
    main()
