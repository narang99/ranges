"""GSM8K by greedy generation, scored as lm-eval's `gsm8k` task scores it.

- Prompt: `shots` solved train problems, then the test question, each as `Question: ...\\nAnswer: ...\\n\\n`.
  - The shots are drawn once with the config's seed and shared by every item. lm-eval draws them per item.
- Generation stops at `Question:`, `</s>`, `<|im_end|>`, the model's end-of-text token, or `max_new_tokens`.
- `strict`: the number after `#### `. `flexible`: the last number in the reply.
  - Both ignore commas, dollar signs and a trailing full stop, in the reply and in the target.

Example prompt, with one shot to keep it short. A run with `shots=5` shows five.
Both problems are real. The shot is not necessarily one the seed draws.

    Question: What is fifteen more than a quarter of 48?
    Answer: A quarter of 48 is 48/4=<<48/4=12>>12.
    The number is 12+15=<<12+15=27>>27.
    #### 27

    Question: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
    Answer:

The model writes the rest. A correct reply could look like this (written by hand, not model output):

    She sells 16 - 3 - 4 = 9 eggs. She makes 9 * 2 = 18 dollars.
    #### 18

The target is `18`.
"""

import random
import re

from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import Gsm8k
from .base import ItemScores, encode, subsample
from .decoding import greedy_replies

STOP_STRINGS = ["Question:", "</s>", "<|im_end|>"]
STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def normalize(number: str) -> str:
    """Answers are compared as strings, so `$1,000.` and `1000` must be written the same way.

    It never converts to a number: `7.0` and `7` still differ.
    """
    return re.sub(r"\.$", "", number.replace(",", "").replace("$", "").strip())


def target(answer: str) -> str:
    """A GSM8K `answer` is the worked solution, then `#### <number>`.

    The working holds other numbers, so only the marker picks the final one reliably.
    """
    return normalize(answer.split("####")[-1])


def strict_answer(reply: str) -> str | None:
    """Needs the right number and the format the shots show. A reply without `#### ` is wrong."""
    match = STRICT.search(reply)
    return normalize(match.group(1)) if match else None


def flexible_answer(reply: str) -> str | None:
    """Ignores the format.

    - Strict drops and flexible holds: the model lost the `####` format.
    - Both drop: the model no longer reaches the right number.
    - Flexible can be wrong where strict is right, if more numbers follow the `####` line.
    """
    matches = FLEXIBLE.findall(reply)
    return normalize(next(g for g in matches[-1] if g)) if matches else None


def few_shot_prefix(train: list[dict], shots: int, seed: int) -> str:
    """A shot is a solved train problem shown before the test question. The model only reads it.

    - Shots show the step by step working and the closing `#### <number>`.
    - The seed fixes the draw, so intact and ablated models see identical prompts.
    """
    examples = random.Random(seed).sample(train, shots)
    return "".join(f"Question: {e['question']}\nAnswer: {e['answer']}\n\n" for e in examples)


class Gsm8kBenchmark:
    name = "gsm8k"

    def __init__(self, cfg: Gsm8k):
        self.cfg = cfg
        self.targets: list[str] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        train = list(load_dataset("openai/gsm8k", "main", split="train"))
        test = subsample(list(load_dataset("openai/gsm8k", "main", split="test")), self.cfg.n_items, self.cfg.seed)
        prefix = few_shot_prefix(train, self.cfg.shots, self.cfg.seed)
        self.targets = [target(row["answer"]) for row in test]
        self.prompts = [encode(tokenizer, f"{prefix}Question: {row['question']}\nAnswer:") for row in test]
        print(f"[gsm8k] {len(test)} items, prompts up to {max(len(p) for p in self.prompts)} tokens")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        replies = greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, STOP_STRINGS)
        return ItemScores(
            metrics={
                "strict": [strict_answer(r) == t for r, t in zip(replies, self.targets)],
                "flexible": [flexible_answer(r) == t for r, t in zip(replies, self.targets)],
            },
            samples=replies,
        )
