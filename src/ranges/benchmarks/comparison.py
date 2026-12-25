"""One benchmark on the intact model and on every ablation arm, compared item by item."""

from typing import NamedTuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..ablation import Ablation
from .base import Benchmark, ItemScores
from .stats import Change, paired_change


class Comparison(NamedTuple):
    items: dict[str, ItemScores]
    """`intact` and every arm."""
    changes: dict[str, dict[str, Change]]
    """Arm to metric to its change from intact."""


@torch.no_grad()
def compare_arms(
    benchmark: Benchmark, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, arms: dict[str, Ablation]
) -> Comparison:
    benchmark.prepare(tokenizer)
    intact = benchmark.evaluate(model, tokenizer)
    for metric, correct in intact.metrics.items():
        print(f"[{benchmark.name}] intact: {metric} {100 * sum(correct) / len(correct):.1f}%", flush=True)
    items = {"intact": intact}
    changes = {}
    for name, arm in arms.items():
        with arm.applied(model):
            items[name] = benchmark.evaluate(model, tokenizer)
        changes[name] = {
            metric: paired_change(intact.metrics[metric], correct) for metric, correct in items[name].metrics.items()
        }
        for metric, change in changes[name].items():
            print(f"[{benchmark.name}] {name}: {metric} {change.intact:.1f} → {change.ablated:.1f}%", flush=True)
    return Comparison(items, changes)
