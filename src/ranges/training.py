"""Gradient descent on the thresholds of a frozen model.

Loss per batch: KL(intact || gated) per read position, plus the sparsity weight times the kept share.
- The kept share is the fraction of (token, neuron) cells outside their band, at real tokens of the gated layers.
- The final weight picks one point on the curve of KL against kept share. Snapshots during the ramp give others.
- An added loss term goes into `accumulate_gradient`. Attention pattern and residual stream terms were tried and
  archived. See `EXPERIMENTS.md`.

The model has no trainable weight, so the graph starts at the first gated layer.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import torch
from pydantic import BaseModel
from transformers import PreTrainedModel

from .ablation import KeptCount
from .batching import ReadBatch
from .config import BandTraining
from .gate import LearnedBands
from .metrics import next_token_log_probs, summed_kl


class ScheduledValues(NamedTuple):
    """The settings that change during training. Each is set once per optimizer step."""

    lr: float
    sparsity_weight: float
    kernel_width: float


class Step(BaseModel):
    """One batch. During early averaging, several batches share one optimizer step."""

    step: int
    epoch: int
    positions: int
    kl: float
    kept_share: float
    loss: float
    lr: float
    sparsity_weight: float
    kernel_width: float


def lr_factor(batch: int, total: int, warmup: int) -> float:
    """The share of the base lr at `batch` of `total`: linear warmup, then half a cosine that ends at 0.

    Why decay: Adam moves a threshold by about lr per step even on a noise gradient. At a constant lr the thresholds
    kept drifting, and the KL ended higher (`exp/open-start-seeds`).
    """
    if batch < warmup:
        return (batch + 1) / warmup
    progress = (batch - warmup) / max(total - warmup - 1, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def linear_ramp(batch: int, ramp: int) -> float:
    return 1.0 if ramp == 0 else min(batch / ramp, 1.0)


def geometric_anneal(start: float, end: float, batch: int, anneal: int) -> float:
    return start * (end / start) ** linear_ramp(batch, anneal)


def scheduled_values(cfg: BandTraining, batch: int, batches_per_epoch: int) -> ScheduledValues:
    def in_batches(epochs: float) -> int:
        return round(epochs * batches_per_epoch)

    return ScheduledValues(
        lr=cfg.lr * lr_factor(batch, in_batches(cfg.epochs), in_batches(cfg.warmup_epochs)),
        sparsity_weight=cfg.sparsity_weight * linear_ramp(batch, in_batches(cfg.sparsity_ramp_epochs)),
        kernel_width=geometric_anneal(cfg.kernel_width_start, cfg.kernel_width, batch, in_batches(cfg.kernel_anneal_epochs)),
    )


def accumulate_gradient(
    model: PreTrainedModel,
    bands: LearnedBands,
    batch: ReadBatch,
    sparsity_weight: float,
    kernel_width: float,
    micro_batch_size: int | None = None,
) -> tuple[float, float]:
    """Add the gradient of the batch's loss to the thresholds. Returns (KL per read position, kept share).

    Each micro-batch's sums are divided by the totals of the whole batch. So the micro-batches add up to the gradient
    of the whole batch, up to floating-point order.
    """
    positions = int(batch.read.sum())
    cells = int(batch.attention_mask.sum()) * bands.cells_per_token()
    kl_total, kept_total = 0.0, 0.0
    for rows in batch.micro_batches(micro_batch_size):
        with torch.no_grad():
            intact = next_token_log_probs(model, rows)
        count = KeptCount(rows.real_tokens())
        with bands.applied(model, count, kernel_width):
            gated = next_token_log_probs(model, rows)
        kl, kept = summed_kl(intact, gated), count.total_kept()
        (kl / positions + sparsity_weight * kept / cells).backward()
        kl_total += float(kl.detach())
        kept_total += float(kept.detach())
        del intact, gated, kl, kept  # free the graph before the next micro-batch builds its own
    return kl_total / positions, kept_total / cells


def average_gradients(bands: LearnedBands, batches: int) -> None:
    for parameter in bands.parameters():
        if batches > 1 and parameter.grad is not None:
            parameter.grad /= batches


def log_step(step: Step) -> None:
    print(
        f"[train] epoch {step.epoch} step {step.step}: kl {step.kl:.4f}, kept {step.kept_share:.4f}, "
        f"loss {step.loss:.4f}, lr {step.lr:.3g}, weight {step.sparsity_weight:.3g}, kernel {step.kernel_width:.3g}",
        flush=True,  # long runs log to a file, which stays empty until the end without a flush
    )


def train(
    model: PreTrainedModel,
    bands: LearnedBands,
    batches: list[ReadBatch],
    cfg: BandTraining,
    after_epoch: Callable[[int], None] | None = None,
) -> list[Step]:
    """Adam on the thresholds. `after_epoch` is called with the number of finished epochs.

    In the first `early_epochs` epochs, several batches are averaged into one optimizer step. This gives a less noisy
    gradient while the thresholds make their first, largest moves.
    """
    model.requires_grad_(False)
    optimizer = torch.optim.Adam(bands.parameters(), lr=cfg.lr)
    steps: list[Step] = []
    for epoch in range(cfg.epochs):
        group_size = cfg.early_batches_per_step if epoch < cfg.early_epochs else 1
        for start in range(0, len(batches), group_size):
            group = batches[start : start + group_size]
            scheduled = scheduled_values(cfg, len(steps), len(batches))
            optimizer.param_groups[0]["lr"] = scheduled.lr
            optimizer.zero_grad()
            for batch in group:
                kl, kept_share = accumulate_gradient(
                    model, bands, batch, scheduled.sparsity_weight, scheduled.kernel_width, cfg.micro_batch_size
                )
                step = Step(
                    step=len(steps),
                    epoch=epoch,
                    positions=int(batch.read.sum()),
                    kl=kl,
                    kept_share=kept_share,
                    loss=kl + scheduled.sparsity_weight * kept_share,
                    **scheduled._asdict(),
                )
                steps.append(step)
                if step.step % cfg.log_every == 0:
                    log_step(step)
            average_gradients(bands, len(group))
            optimizer.step()
            bands.keep_median_inside()
        if after_epoch is not None:
            after_epoch(epoch + 1)
    return steps
