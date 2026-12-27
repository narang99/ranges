"""HumanEval+ and MBPP+ (EvalPlus, arXiv 2305.01210): the original problems with many more tests per problem. Zero shot.

- The extra tests catch missed edge cases that the original tests let through.
- HumanEval+: the prompt is the signature and docstring, as in `humaneval`. All 164 problems.
- MBPP+: the prompt is a docstring with the task and its first test, EvalPlus's format for base models. The test gives
  the function name. 378 problems. The model writes whole functions, so generation does not stop at a new `def`.
- `base` runs the original tests, `plus` the extended ones, on the same completion.
- `plus_unfenced` runs the extended tests on the text before the first markdown fence. See `code_execution`.
"""

from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import HumanEvalPlus, MbppPlus
from .base import ItemScores, encode, subsample
from .code_execution import before_fence, pass_each
from .decoding import greedy_replies
from .humaneval import STOP_STRINGS as HUMANEVAL_STOPS
from .humaneval import program as humaneval_program

HUMANEVAL_PLUS = ("evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b")
MBPP_PLUS = ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077")
MBPP_STOPS = ['\n"""', "\nassert", "\nif __name__", "\nprint(", "\nclass Test"]


def mbpp_prompt(problem: dict) -> str:
    return f'"""\n{problem["prompt"].strip()}\n{problem["test_list"][0].strip()}\n"""\n'


def mbpp_program(completion: str, imports: list[str], tests: str) -> str:
    return "\n".join([*imports, completion, "", tests, ""])


def code_scores(base: list[str], plus: list[str], unfenced: list[str], completions: list[str], timeout: float) -> ItemScores:
    return ItemScores(
        metrics={
            "base": pass_each(base, timeout),
            "plus": pass_each(plus, timeout),
            "plus_unfenced": pass_each(unfenced, timeout),
        },
        samples=completions,
    )


class HumanEvalPlusBenchmark:
    name = "humaneval_plus"

    def __init__(self, cfg: HumanEvalPlus):
        self.cfg = cfg
        self.problems: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        path, revision = HUMANEVAL_PLUS
        original = {row["task_id"]: row["test"] for row in load_dataset("openai/openai_humaneval", split="test")}
        rows = [{**row, "base_test": original[row["task_id"]]} for row in load_dataset(path, revision=revision, split="test")]
        self.problems = subsample(rows, self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, p["prompt"]) for p in self.problems]
        print(f"[{self.name}] {len(self.problems)} problems")

    def score(self, completions: list[str]) -> ItemScores:
        pairs = list(zip(self.problems, completions, strict=True))
        return code_scores(
            base=[humaneval_program({**p, "test": p["base_test"]}, c) for p, c in pairs],
            plus=[humaneval_program(p, c) for p, c in pairs],
            unfenced=[humaneval_program(p, before_fence(c)) for p, c in pairs],
            completions=completions,
            timeout=self.cfg.test_timeout,
        )

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        return self.score(
            greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, HUMANEVAL_STOPS)
        )


class MbppPlusBenchmark:
    name = "mbpp_plus"

    def __init__(self, cfg: MbppPlus):
        self.cfg = cfg
        self.problems: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        path, revision = MBPP_PLUS
        self.problems = subsample(list(load_dataset(path, revision=revision, split="test")), self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, mbpp_prompt(p)) for p in self.problems]
        print(f"[{self.name}] {len(self.problems)} problems")

    def score(self, completions: list[str]) -> ItemScores:
        pairs = list(zip(self.problems, completions, strict=True))
        return code_scores(
            base=[mbpp_program(c, p["test_imports"], "\n".join(p["test_list"])) for p, c in pairs],
            plus=[mbpp_program(c, p["test_imports"], p["test"]) for p, c in pairs],
            unfenced=[mbpp_program(before_fence(c), p["test_imports"], p["test"]) for p, c in pairs],
            completions=completions,
            timeout=self.cfg.test_timeout,
        )

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        return self.score(
            greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, MBPP_STOPS)
        )
