"""How far an ablated model's next-token predictions are from the intact model's, on real text."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import Ablation, KeptCount
from .batching import ReadBatch

LogProbs = Float[Tensor, "position vocab"]


def next_token_log_probs(model: PreTrainedModel, batch: ReadBatch) -> LogProbs:
    """At the read positions only. A log-softmax over the whole batch would take much more memory."""
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    return logits[batch.read].float().log_softmax(-1)


def summed_kl(intact: LogProbs, ablated: LogProbs) -> Float[Tensor, ""]:
    """KL(intact || ablated), summed over positions."""
    return F.kl_div(ablated, intact, log_target=True, reduction="sum")


def summed_loss(log_probs: LogProbs, next_tokens: Int[Tensor, " position"]) -> float:
    return float(-log_probs.gather(-1, next_tokens[:, None]).sum())


class ArmScore(BaseModel):
    positions: int
    kl: float
    """KL(intact || ablated) per read position, in nats."""
    loss_intact: float
    loss_ablated: float
    loss_change: float
    kept_share: float
    """Kept fraction of the gated cells, at real tokens."""
    kept_share_per_layer: dict[int, float]


@dataclass
class ArmTotals:
    positions: int = 0
    kl: float = 0.0
    loss_intact: float = 0.0
    loss_ablated: float = 0.0
    kept: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    cells: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def add_count(self, count: KeptCount) -> None:
        for layer, kept in count.kept.items():
            self.kept[layer] += int(kept)
            self.cells[layer] += count.cells[layer]

    def score(self) -> ArmScore:
        if not self.positions:
            raise ValueError("The text has no readable next-token positions")
        per_layer = {layer: self.kept[layer] / self.cells[layer] for layer in self.kept}
        return ArmScore(
            positions=self.positions,
            kl=self.kl / self.positions,
            loss_intact=self.loss_intact / self.positions,
            loss_ablated=self.loss_ablated / self.positions,
            loss_change=(self.loss_ablated - self.loss_intact) / self.positions,
            kept_share=sum(self.kept.values()) / sum(self.cells.values()),
            kept_share_per_layer=per_layer,
        )


@torch.no_grad()
def score_arms(model: PreTrainedModel, batches: Iterable[ReadBatch], arms: dict[str, Ablation]) -> dict[str, ArmScore]:
    """Every arm on the same text. Each batch's intact predictions are computed once and shared."""
    totals = {name: ArmTotals() for name in arms}
    for batch in batches:
        intact = next_token_log_probs(model, batch)
        next_tokens = batch.next_tokens()
        loss_intact = summed_loss(intact, next_tokens)
        for name, arm in arms.items():
            count = KeptCount(batch.real_tokens())
            with arm.applied(model, count):
                ablated = next_token_log_probs(model, batch)
            total = totals[name]
            total.positions += len(next_tokens)
            total.kl += float(summed_kl(intact, ablated))
            total.loss_intact += loss_intact
            total.loss_ablated += summed_loss(ablated, next_tokens)
            total.add_count(count)
            del ablated  # two sets of log-probs next to the model do not fit a T4 at large batches
    return {name: total.score() for name, total in totals.items()}
