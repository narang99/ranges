"""What every benchmark shares: the protocol, per-item scores, tokenizing and subsampling."""

import random
from typing import Protocol

from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class ItemScores(BaseModel):
    """Per-item correctness for each metric, in item order, so arms can be compared item by item."""

    metrics: dict[str, list[bool]]
    samples: list[str] = []
    """Generated text per item, for generation benchmarks."""


class Benchmark(Protocol):
    """A benchmark never knows about ablation. The caller wraps `evaluate` in an arm's hooks."""

    name: str

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Load, subsample and tokenize once."""

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        """Run the model and score every item."""


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def subsample[T](items: list[T], n_items: int | None, seed: int) -> list[T]:
    """A fixed random subset, kept in the dataset's order."""
    if n_items is None or n_items >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n_items))
    return [items[i] for i in keep]
