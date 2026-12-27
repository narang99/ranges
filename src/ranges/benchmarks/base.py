"""What every benchmark shares: the protocol, per-item scores, tokenizing and subsampling."""

import random
from abc import ABC, abstractmethod
from typing import Protocol

from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .decoding import greedy_replies


class ItemScores(BaseModel):
    """Per-item correctness for each metric, in item order, so arms can be compared item by item."""

    metrics: dict[str, list[bool]]
    samples: list[str] = []
    """Generated text per item, for generation benchmarks."""


class Benchmark(Protocol):
    """A benchmark never knows about ablation. The caller wraps `evaluate` in an arm's hooks.

    Multiple choice (`multiple_choice.MultipleChoice`) implements only this protocol. Generation benchmarks share
    `GenerationBenchmark`, which also exposes their prompts and scoring.
    """

    name: str

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Load, subsample and tokenize once."""

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        """Run the model and score every item."""


class GenerationBenchmark(ABC):
    """A benchmark answered by greedy generation: prompts in, one reply per prompt, then `score`.

    Scoring is separate from generating, so other decoders (`ranges.attention_swap`) can score the same items.
    The config carries `max_new_tokens` and `batch_size`.
    """

    name: str
    stops: list[str]
    """Generation stops at any of these. They are cut from the reply."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.prompts: list[list[int]] = []

    @abstractmethod
    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Load, subsample and tokenize once: fill `prompts` and what `score` needs."""

    @abstractmethod
    def score(self, replies: list[str]) -> ItemScores:
        """The scores of one reply per prompt, in prompt order."""

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        return self.score(
            greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, self.stops)
        )


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def subsample[T](items: list[T], n_items: int | None, seed: int) -> list[T]:
    """A fixed random subset, kept in the dataset's order."""
    if n_items is None or n_items >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n_items))
    return [items[i] for i in keep]
