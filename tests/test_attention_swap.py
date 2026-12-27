"""Pattern swaps: the donor half is the plain donor, own patterns change nothing, and a swap moves the running half."""

import torch

from ranges.ablation import TopKAblation, zero_fill
from ranges.attention_swap import FollowRunningHalf, swapped, swapped_replies
from ranges.benchmarks.base import GenerationBenchmark, ItemScores
from ranges.benchmarks.decoding import greedy_replies


def eager(model):
    model.set_attn_implementation("eager")
    return model


def sparse_arm(model):
    return TopKAblation(4, [0, 1], zero_fill(model, [0, 1], "mlp"), "mlp")


def last_logits(model, ids, donor=None, running=None, swap=False):
    if not swap:
        context = running.applied(model) if running is not None else torch.no_grad()
        with context:
            return model(input_ids=ids).logits[:, -1]
    with swapped(model, donor, running, len(ids)):
        return model(input_ids=ids.repeat(2, 1)).logits[:, -1]


IDS = torch.tensor([[5, 9, 3, 77, 12, 40, 8], [1, 2, 3, 4, 5, 6, 7]])


def test_the_donor_half_is_the_plain_donor(model):
    model, arm = eager(model), sparse_arm(model)
    both = last_logits(model, IDS, donor=None, running=arm, swap=True)
    torch.testing.assert_close(both[:2], last_logits(model, IDS))


def test_own_patterns_change_nothing(model):
    model, arm = eager(model), sparse_arm(model)
    both = last_logits(model, IDS, donor=arm, running=arm, swap=True)
    torch.testing.assert_close(both[2:], last_logits(model, IDS, running=arm))


def test_intact_patterns_move_the_ablated_half(model):
    model, arm = eager(model), sparse_arm(model)
    swapped_logits = last_logits(model, IDS, donor=None, running=arm, swap=True)[2:]
    ablated, intact = last_logits(model, IDS, running=arm), last_logits(model, IDS)
    assert (swapped_logits - ablated).abs().max() > 1e-3
    assert not torch.allclose(swapped_logits, intact), "values and MLPs stay the ablated model's own"


def test_the_donor_half_follows_the_running_half():
    scores = torch.tensor([[9.0, 0.0], [0.0, 1.0]])
    assert FollowRunningHalf()(None, scores).argmax(-1).tolist() == [1, 1]


class NumberTokenizer:
    pad_token_id = 0
    eos_token_id = 127

    def decode(self, tokens: list[int]) -> str:
        return "".join(f"{token} " for token in tokens)


class Prompts(GenerationBenchmark):
    name = "prompts"
    stops = ["never"]

    def prepare(self, tokenizer) -> None:
        self.prompts = [[5, 6], [9, 8, 7, 6, 5], [3]]

    def score(self, replies: list[str]) -> ItemScores:
        return ItemScores(metrics={}, samples=replies)


class Settings:
    max_new_tokens = 5
    batch_size = 2


def test_an_intact_donor_for_an_intact_model_gives_the_plain_replies(model):
    model, tokenizer = eager(model), NumberTokenizer()
    benchmark = Prompts(Settings())
    benchmark.prepare(tokenizer)
    plain = greedy_replies(model, tokenizer, benchmark.prompts, 5, 2, benchmark.stops)
    assert swapped_replies(model, tokenizer, benchmark, None, None) == plain
