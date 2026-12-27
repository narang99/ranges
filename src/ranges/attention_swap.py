"""Generation where one model's attention heads look where another model's heads look.

The question: does the learned band lose its written answers because its heads look in the wrong places? Here the
learned-band model (the running model) borrows the attention patterns of the intact model (the donor).

- The donor and the running model are two halves of one batch that read the same text. Both sit at the same layer at the
  same time. Each layer computes the donor half's softmax weights and uses them for both halves. Nothing is stored.
- Values, MLP outputs and the residual stream stay each half's own. Only the attention weights are shared.
- The running half picks each next token, and both halves read it on the next step.
- The swap is an upper bound on what better patterns could recover: the intact patterns carry the intact model's knowledge.

Eager attention is needed, because only it computes the weights. The plain arms of a comparison must then also run
with eager attention, since its rounding differs from the fused kernels.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3
from jaxtyping import Float
from torch import Tensor
from transformers import LogitsProcessor, LogitsProcessorList, PreTrainedModel, PreTrainedTokenizerBase

from .ablation import Ablation
from .batching import Batch, batches, longest_first, map_rows
from .benchmarks.base import GenerationBenchmark, ItemScores
from .benchmarks.decoding import batch_replies


@contextmanager
def donor_attention_patterns() -> Iterator[None]:
    """Inside the context, eager attention uses the first half's weights for both halves of every batch."""
    original = qwen3.eager_attention_forward

    def shared(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        half = query.shape[0] // 2
        donor_mask = None if attention_mask is None else attention_mask[:half]
        donor, weights = original(module, query[:half], key[:half], value[:half], donor_mask, scaling, dropout, **kwargs)
        running = weights @ qwen3.repeat_kv(value[half:], module.num_key_value_groups)
        return torch.cat([donor, running.transpose(1, 2).contiguous()]), None

    qwen3.eager_attention_forward = shared
    try:
        yield
    finally:
        qwen3.eager_attention_forward = original


class FollowRunningHalf(LogitsProcessor):
    """The donor half gets the running half's scores, so greedy decoding gives both halves the running half's token."""

    def __call__(self, input_ids: Tensor, scores: Float[Tensor, "batch vocab"]) -> Float[Tensor, "batch vocab"]:
        half = len(scores) // 2
        return torch.cat([scores[half:], scores[half:]])


def halves(batch_rows: int, first: bool, device: torch.device) -> Tensor:
    """A row mask over a doubled batch: the first or the second half."""
    in_first = torch.arange(2 * batch_rows, device=device) < batch_rows
    return in_first if first else ~in_first


@contextmanager
def swapped(model: PreTrainedModel, donor: Ablation | None, running: Ablation | None, batch_rows: int) -> Iterator[None]:
    """Hooks for a doubled batch: `donor` on the first half, `running` on the second, and shared patterns. None: intact."""
    with ExitStack() as stack:
        for arm, first in ((donor, True), (running, False)):
            if arm is not None:
                stack.enter_context(arm.applied(model, rows=halves(batch_rows, first, model.device)))
        stack.enter_context(donor_attention_patterns())
        yield


def doubled(batch: Batch) -> Batch:
    return Batch(batch.input_ids.repeat(2, 1), batch.attention_mask.repeat(2, 1), batch.index)


@torch.no_grad()
def swapped_replies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    benchmark: GenerationBenchmark,
    donor: Ablation | None,
    running: Ablation | None,
) -> list[str]:
    """The running model's greedy replies to the benchmark's prompts, with the donor's attention patterns.

    `benchmark.cfg.batch_size` prompts share a batch, so the doubled batch holds twice as many rows.
    """
    if model.config._attn_implementation != "eager":
        raise ValueError("Pattern swaps need eager attention: model.set_attn_implementation('eager')")
    cfg = benchmark.cfg
    order = longest_first(benchmark.prompts)

    def reply(batch: Batch) -> list[str]:
        rows = len(batch.index)
        with swapped(model, donor, running, rows):
            both = batch_replies(
                model, tokenizer, doubled(batch), cfg.max_new_tokens, benchmark.stops, LogitsProcessorList([FollowRunningHalf()])
            )
        return both[rows:]

    batched = batches(benchmark.prompts, tokenizer.pad_token_id, cfg.batch_size, model.device, side="left", order=order)
    return map_rows(batched, reply)


def swapped_scores(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    benchmark: GenerationBenchmark,
    donor: Ablation | None,
    running: Ablation | None,
) -> ItemScores:
    return benchmark.score(swapped_replies(model, tokenizer, benchmark, donor, running))
