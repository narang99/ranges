"""Build the text files that the training and held-out configs read. CPU, downloads from the Hub.

    python scripts/prepare_text.py

Writes to runs/text/: `imdb_train.jsonl` (training), `imdb_test.jsonl` and `python_valid.jsonl` (held out).
"""

from itertools import islice

from ranges.artifacts import RUNS
from ranges.prepared_text import balanced_imdb_reviews, python_excerpts, write_texts

SEED = 0
IMDB_PER_CLASS = {"train": 200, "test": 100}
PYTHON_FILES = 150


def main() -> None:
    for split, per_class in IMDB_PER_CLASS.items():
        write_texts(balanced_imdb_reviews(split, per_class, SEED), RUNS / "text" / f"imdb_{split}.jsonl")
    write_texts(list(islice(python_excerpts(SEED), PYTHON_FILES)), RUNS / "text" / "python_valid.jsonl")


if __name__ == "__main__":
    main()
