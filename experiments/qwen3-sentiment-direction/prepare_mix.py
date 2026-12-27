"""Web prose and math text for the Qwen3-8B mix, as JSONL excerpts. CPU, streams from the Hub.

    python experiments/qwen3-sentiment-direction/prepare_mix.py

- FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, sample-10BT): excerpts from one parquet file.
- open-web-math (`open-web-math/open-web-math`): excerpts from one parquet file, held-out excerpts from another.
  The two files hold different documents, so the held-out math never overlaps calibration or training.
- One excerpt per document, up to EXCERPT_CHARS long from a random line start, as in `prepare_code.py`, so the text
  covers many documents. The Python part of the mix is `prepare_code.py` as is.
- Calibration and training read the same `*_train.jsonl`: calibration takes its first windows and training skips
  them (`skip_tokens`), so the two never share a window.
- Writes `runs/qwen3-8b-mix-text/{fineweb_train,math_train,math_valid}.jsonl` (`text`, `url`).
"""

import json
import random
import re
from pathlib import Path

from datasets import load_dataset

OUT = Path("runs/qwen3-8b-mix-text")
SEED = 0
EXCERPT_CHARS = 1500
MIN_CHARS = 500
FINEWEB = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
MATH = ("open-web-math/open-web-math", "fde8ef8de2300f5e778f56261843dab89f230815")
SOURCES = {
    # name: (dataset, revision, parquet file, documents). An excerpt is roughly 300 to 450 tokens, so each file holds
    # more than the configs read: fineweb 9.6k calibration + 40k training, math 12k + 50k, held-out math 8k.
    "fineweb_train": (*FINEWEB, "sample/10BT/000_00000.parquet", 400),
    "math_train": (*MATH, "data/train-00000-of-00114-5a023365406cb9c4.parquet", 400),
    "math_valid": (*MATH, "data/train-00001-of-00114-e32fc2813a15f61c.parquet", 100),
}


def excerpt(text: str, rng: random.Random) -> str:
    starts = [0] + [m.end() for m in re.finditer("\n", text) if m.end() + EXCERPT_CHARS <= len(text)]
    return text[(start := rng.choice(starts)) : start + EXCERPT_CHARS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, revision, file, n_docs) in SOURCES.items():
        rng = random.Random(SEED)
        rows = load_dataset(path, revision=revision, data_files=file, split="train", streaming=True)
        kept = []
        for row in rows.shuffle(seed=SEED, buffer_size=2000):
            if len(row["text"]) >= MIN_CHARS:
                kept.append({"text": excerpt(row["text"], rng), "url": row.get("url")})
            if len(kept) == n_docs:
                break
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
        print(f"[saved] {name}.jsonl: {len(kept)} excerpts, {sum(len(r['text']) for r in kept)} chars")


if __name__ == "__main__":
    main()
