"""CRUXEval output prediction (arXiv 2401.03065): given a short function and an input, write what it returns.

- Prompt: the paper's direct format with its two worked examples, no chain of thought. The answer is one short literal,
  so this tests following code without a long generation.
- The reply must be a literal. It is parsed with `ast.literal_eval` and compared with the true output, so `'a'` equals
  `"a"`, and an expression or a call to `f` is wrong. Python equality applies: `1`, `1.0` and `True` are equal.
"""

import ast

from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import CruxEvalOutput
from .base import ItemScores, encode, subsample
from .decoding import greedy_replies

DATASET = ("cruxeval-org/cruxeval", "b96af0450242eb4da433032b90998f25588a5d0f")
STOP_STRINGS = ["[/ANSWER]", "[PYTHON]"]
INSTRUCTIONS = """You are given a Python function and an assertion containing an input to the function. Complete the \
assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the \
provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. \
Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

"""


def prompt(row: dict) -> str:
    return f"{INSTRUCTIONS}[PYTHON]\n{row['code']}\nassert f({row['input']}) == ??\n[/PYTHON]\n[ANSWER]\n"


def predicted_literal(reply: str, call: str) -> str:
    """The text after `assert f(<input>) ==`. The input may itself hold `==`, so the known call is removed first."""
    reply = reply.strip()
    prefix = f"assert {call} =="
    return reply.removeprefix(prefix).strip() if reply.startswith(prefix) else reply.split("==")[-1].strip()


def same_literal(predicted: str, expected: str) -> bool:
    try:
        return bool(ast.literal_eval(predicted) == ast.literal_eval(expected))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return predicted == expected


class CruxEvalOutputBenchmark:
    name = "cruxeval_output"

    def __init__(self, cfg: CruxEvalOutput):
        self.cfg = cfg
        self.rows: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        path, revision = DATASET
        self.rows = subsample(list(load_dataset(path, revision=revision, split="test")), self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, prompt(row)) for row in self.rows]
        print(f"[{self.name}] {len(self.rows)} functions")

    def score(self, replies: list[str]) -> ItemScores:
        correct = [
            same_literal(predicted_literal(reply, f"f({row['input']})"), row["output"])
            for reply, row in zip(replies, self.rows, strict=True)
        ]
        return ItemScores(metrics={"correct": correct}, samples=replies)

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        return self.score(
            greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, STOP_STRINGS)
        )
