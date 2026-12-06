"""Balanced IMDB review text for threshold training and held-out KL. CPU, downloads `stanfordnlp/imdb`.

    python experiments/qwen3-sentiment-direction/prepare_text.py

- IMDB's splits are sorted by label, and corpus streaming shuffles with a 1,000-row buffer, so a streamed slice would
  be all one class. This writes shuffled, label-balanced JSONL files instead (`text` field, `<br />` turned into newlines).
- `runs/qwen3-0.6b-sentiment-text/imdb_train.jsonl`: 200 reviews per class from the train split (threshold training).
- `runs/qwen3-0.6b-sentiment-text/imdb_test.jsonl`: 100 per class from the test split (held-out KL).
- The direction itself uses SST-2 (`direction.py`), a different dataset, so the gate never saw those sentences.
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path("runs/qwen3-0.6b-sentiment-text")
SEED = 0


def balanced(split: str, per_class: int) -> list[str]:
    rows = load_dataset("stanfordnlp/imdb", split=split)
    rng = random.Random(SEED)
    picked = []
    for label in (0, 1):
        texts = [r["text"] for r in rows if r["label"] == label]
        picked += rng.sample(texts, per_class)
    rng.shuffle(picked)
    return [t.replace("<br /><br />", "\n").replace("<br />", "\n") for t in picked]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split, per_class in (("train", 200), ("test", 100)):
        texts = balanced(split, per_class)
        (OUT / f"imdb_{split}.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
        print(f"[saved] imdb_{split}.jsonl: {len(texts)} reviews")


if __name__ == "__main__":
    main()
