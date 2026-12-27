"""Batched greedy decoding with stop strings, shared by the generation benchmarks.

Batches are left padded. Position ids follow the attention mask, so padding does not shift a row. Which rows share a
batch can still change a reply: rounding differs, and near-ties flip. Compare arms at the same batch size only.
"""

import torch
from jaxtyping import Int
from torch import Tensor
from transformers import (
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
)

from ..batching import Batch, batches, longest_first, map_rows

STOP_TAIL_TOKENS = 12


def cut_at_stop(reply: str, stops: list[str]) -> str:
    cuts = [reply.index(stop) for stop in stops if stop in reply]
    return reply[: min(cuts)] if cuts else reply


class StopOnStrings(StoppingCriteria):
    """Per row: done once the tail of its generated text holds a stop string.

    - A base model often follows its answer with a new question. An end token alone would not stop it.
    - The prompt is skipped, because few-shot examples already hold the stop strings.
    - Only the tail is decoded: a new stop string can only be at the end, and this runs at every step.
    - The stop string stays in the output. `cut_at_stop` removes it.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, prompt_width: int, stops: list[str]):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.stops = stops

    def __call__(self, input_ids: Int[Tensor, "batch seq"], scores: Tensor, **kwargs) -> torch.BoolTensor:
        generated = input_ids[:, self.prompt_width :]
        tails = [self.tokenizer.decode(row[-STOP_TAIL_TOKENS:].tolist()) for row in generated]
        return torch.tensor([any(stop in tail for stop in self.stops) for tail in tails], device=input_ids.device)


def end_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    return sorted({token for token in (tokenizer.eos_token_id, tokenizer.pad_token_id) if token is not None})


def batch_replies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    batch: Batch,
    max_new_tokens: int,
    stops: list[str],
    logits_processor: LogitsProcessorList | None = None,
) -> list[str]:
    """Greedy replies of one left-padded batch, without end tokens and cut at the first stop string.

    `logits_processor` may change the scores before each greedy pick (`ranges.attention_swap` uses this).
    """
    prompt_width = batch.input_ids.shape[1]
    end_tokens = end_token_ids(tokenizer)
    out = model.generate(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=end_tokens,
        stopping_criteria=StoppingCriteriaList([StopOnStrings(tokenizer, prompt_width, stops)]),
        logits_processor=logits_processor,
    )
    written = [[token for token in row if token not in end_tokens] for row in out[:, prompt_width:].tolist()]
    return [cut_at_stop(tokenizer.decode(tokens), stops) for tokens in written]


@torch.no_grad()
def greedy_replies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    stops: list[str],
) -> list[str]:
    """Rows are batched longest first. Replies come back in prompt order."""
    order = longest_first(prompts)
    batched = batches(prompts, tokenizer.pad_token_id, batch_size, model.device, side="left", order=order)
    return map_rows(batched, lambda batch: batch_replies(model, tokenizer, batch, max_new_tokens, stops))
