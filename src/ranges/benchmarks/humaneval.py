"""HumanEval code completion for base models: greedy completion of a function body, scored by its unit tests.

- Prompt: the problem's signature and docstring, as is. The model writes the body.
- Generation stops at the next top-level statement (`\\ndef `, `\\nclass `, `\\nif __name__`, `\\nprint(`, `\\n#`), the
  usual HumanEval stop strings. A helper the model meant to write below the function is therefore cut off.
- Problems come from a JSONL file (task_id, entry_point, prompt, test), so a fixed subset can be rerun under every arm.
- A completion passes when prompt + completion + the tests run without error (`code_execution`).
"""

import json
from pathlib import Path

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import HumanEval
from .base import ItemScores, encode, subsample
from .code_execution import pass_each
from .decoding import greedy_replies

STOP_STRINGS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#"]


def load_problems(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def program(problem: dict, completion: str) -> str:
    return f"{problem['prompt']}{completion}\n\n{problem['test']}\ncheck({problem['entry_point']})\n"


class HumanEvalBenchmark:
    name = "humaneval"

    def __init__(self, cfg: HumanEval):
        self.cfg = cfg
        self.problems: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.problems = subsample(load_problems(self.cfg.problems), self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, p["prompt"]) for p in self.problems]
        print(f"[humaneval] {len(self.problems)} problems from {self.cfg.problems}")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        completions = greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, STOP_STRINGS)
        return ItemScores(
            metrics={"pass": pass_each([program(p, c) for p, c in zip(self.problems, completions)], self.cfg.test_timeout)},
            samples=completions,
        )
