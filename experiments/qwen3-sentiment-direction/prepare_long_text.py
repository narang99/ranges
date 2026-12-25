"""Long real text for training on long windows. CPU, downloads WikiText-2.

    python experiments/qwen3-sentiment-direction/prepare_long_text.py

- WikiText rows are single paragraphs, too short for windows of several hundred tokens. This joins the train split's rows,
  in order, into documents of about 12,000 characters.
- Writes `runs/qwen3-0.6b-long-text/wikitext_train.jsonl` (`text` field). The validation split is not touched.
"""

import json
from pathlib import Path

from datasets import load_dataset

OUT = Path("runs/qwen3-0.6b-long-text/wikitext_train.jsonl")
CHARACTERS = 12_000


def main() -> None:
    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    documents = [text[i : i + CHARACTERS] for i in range(0, len(text), CHARACTERS)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps({"text": d}) + "\n" for d in documents))
    print(f"[saved] {OUT}: {len(documents)} documents")


if __name__ == "__main__":
    main()
