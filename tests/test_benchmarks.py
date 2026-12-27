"""Scoring rules of the benchmarks, on a tiny model and on written replies."""

import math

import pytest
import torch

from ranges.ablation import TopKAblation
from ranges.benchmarks.base import ItemScores, subsample
from ranges.benchmarks.code_execution import passes
from ranges.benchmarks.comparison import compare_arms
from ranges.benchmarks.decoding import StopOnStrings, cut_at_stop, greedy_replies
from ranges.benchmarks.gsm8k import flexible_answer, strict_answer, target
from ranges.benchmarks.humaneval import program
from ranges.benchmarks.multiple_choice import TokenizedOption, continuation_log_probs
from ranges.benchmarks.stats import paired_change


def test_continuation_scores_match_a_manual_pass(model):
    rows = [TokenizedOption([1, 2, 3], [4, 5]), TokenizedOption([1, 2, 3, 4], [8])]
    expected = []
    for row in rows:
        log_probs = model(input_ids=torch.tensor([row.context + row.continuation])).logits[0].log_softmax(-1)
        start = len(row.context) - 1
        expected.append(sum(float(log_probs[start + i, token]) for i, token in enumerate(row.continuation)))
    assert continuation_log_probs(model, rows, pad_id=0, batch_size=2) == pytest.approx(expected, rel=1e-4)


class NumberTokenizer:
    """Token 7 decodes to `7 `. Ids 0 and 127 end a text."""

    pad_token_id = 0
    eos_token_id = 127

    def decode(self, tokens: list[int]) -> str:
        return "".join(f"{token} " for token in tokens)


def test_batched_greedy_replies_match_one_row_at_a_time(model):
    prompts = [[5, 6], [9, 8, 7, 6, 5], [3]]
    expected = []
    for prompt in prompts:
        ids = list(prompt)
        for _ in range(6):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        expected.append(NumberTokenizer().decode(ids[len(prompt) :]))
    assert greedy_replies(model, NumberTokenizer(), prompts, 6, batch_size=3, stops=["never"]) == expected


def test_stop_strings_count_only_in_the_reply():
    stopping = StopOnStrings(NumberTokenizer(), prompt_width=2, stops=["7 7"])
    assert stopping(torch.tensor([[7, 7, 1, 7], [1, 1, 7, 7]]), None).tolist() == [False, True]
    assert cut_at_stop("a = 1\ndef f", ["\nclass ", "\ndef "]) == "a = 1"


def test_gsm8k_answers():
    reply = "She makes 9 * 2 = $1,018.\n#### 1,018.\nThen 5"
    assert target("work 3\n#### 1,018") == "1018"
    assert strict_answer(reply) == "1018" and flexible_answer(reply) == "5"
    assert strict_answer("it is 18") is None and flexible_answer("it is 18") == "18"


def test_humaneval_runs_the_unit_tests():
    problem = {"prompt": "def one():\n", "test": "def check(f):\n    assert f() == 1", "entry_point": "one"}
    assert passes(program(problem, "    return 1"), timeout=20)
    assert not passes(program(problem, "    return 2"), timeout=20)
    assert not passes("while True: pass", timeout=0.5)


def test_paired_change():
    change = paired_change([True, True, False, True], [True, False, False, False])
    assert (change.intact, change.ablated, change.change) == (75, 25, -50)
    assert change.sem == pytest.approx(100 * math.sqrt((1 / 3) / 4))
    with pytest.raises(ValueError):
        paired_change([True], [True])


def test_subsample_is_fixed_and_keeps_the_order():
    picked = subsample(list(range(100)), 10, seed=0)
    assert picked == sorted(picked) == subsample(list(range(100)), 10, seed=0) and len(picked) == 10
    assert subsample([1, 2], 5, seed=0) == [1, 2]


class NextTokenBenchmark:
    """Item i is right if the model's next token after i is the intact model's."""

    name = "toy"

    def prepare(self, tokenizer) -> None:
        self.targets = None

    def evaluate(self, model, tokenizer) -> ItemScores:
        predicted = model(input_ids=torch.arange(1, 41)[:, None]).logits[:, -1].argmax(-1)
        self.targets = predicted if self.targets is None else self.targets
        return ItemScores(metrics={"same": (predicted == self.targets).tolist()})


def test_every_arm_is_compared_with_the_intact_model(model):
    arms = {
        "all": TopKAblation(64, [0, 1], torch.zeros(2, 64), "mlp"),
        "none": TopKAblation(1, [0, 1], torch.zeros(2, 64), "mlp"),
    }
    items, changes = compare_arms(NextTokenBenchmark(), model, None, arms)
    assert list(items) == ["intact", "all", "none"] and all(items["intact"].metrics["same"])
    assert changes["all"]["same"].change == 0 and changes["none"]["same"].change < 0
