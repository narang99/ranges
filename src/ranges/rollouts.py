"""Continue training band thresholds on text a model writes, instead of on corpus text only.

- `learned_bands` reads the KL on corpus text, so the gated model is never trained on a prefix that holds its own
  mistakes. When it generates, one wrong token puts it on text it has not seen in training.
- Here a prompt of corpus text is continued for K tokens, and KL(intact || gated) is read at each of those K tokens.
  - Written by the gated model, this is on-policy distillation (Agarwal et al. 2023, arXiv 2306.13649).
  - Written by the intact model, it is the control: generated text of the same length, without the gate's mistakes.
- The sampled tokens are constants. No gradient goes through the choice of a token, only through the gate that reads it.
- Loss, sparsity term and threshold gradient are those of `learned_bands`.
- `attention_weight` adds KL(intact || gated) of every head's attention pattern, at every real token of prompt and
  continuation. The output KL alone does not stop the heads from looking elsewhere.
"""

from contextlib import nullcontext

import torch
from jaxtyping import Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import Poles, ReadBatch, next_token_log_probs, summed_kl
from .config import RolloutTraining
from .learned_bands import (
    ActiveCount,
    LearnedBands,
    backward_batch,
    backward_with_attention,
    gated,
    micro_batches,
    recorded_patterns,
    scheduled_lr_factor,
    summed_pattern_kl,
)
from .models import ModelAdapter

Prompts = Int[Tensor, "prompt seq"]


def continue_bands(poles: Poles, trained: Poles, layers: list[int], eps: float) -> LearnedBands:
    """Bands that start at `trained` thresholds, in the units of `poles`, and keep growing from the replacement."""
    if trained.pairs_low is not None:
        raise ValueError("Only two-threshold gates can be continued")
    bands = LearnedBands(poles, layers, eps, start_open=True)
    rows = [trained.row(layer) for layer in layers]
    if not torch.allclose(bands.replacement, trained.replacement[rows].float()):
        raise ValueError("The trained gate uses other replacements than the poles file")
    with torch.no_grad():
        bands.d_lo.copy_((trained.low[rows].float() - bands.start_low) / bands.width)
        bands.d_hi.copy_((trained.high[rows].float() - bands.start_high) / bands.width)
    return bands


def rollout_batch(written: Int[Tensor, "batch seq"], prompt_tokens: int, end_token: int) -> ReadBatch:
    """Reads the KL at the positions that predict a generated token, up to and including the first end token."""
    generated = written[:, prompt_tokens:]
    ended_before = (generated == end_token).cumsum(1) - (generated == end_token).long() > 0
    real = torch.ones_like(written, dtype=torch.bool)
    real[:, prompt_tokens:] = ~ended_before
    read = torch.zeros_like(real)
    read[:, prompt_tokens - 1 : -1] = real[:, prompt_tokens:]
    return ReadBatch(written, real.long(), read)


@torch.no_grad()
def write_rollouts(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: LearnedBands | None,
    prompts: Prompts,
    tokens: int,
    greedy_rows: int,
    end_token: int,
) -> Int[Tensor, "prompt seq"]:
    """Prompts with their continuations. The first `greedy_rows` are greedy, the rest sampled at temperature 1.

    `bands` None: the intact model writes. All prompts have the same length, so nothing is padded on the left.
    """
    parts = []
    for rows, sample in [(prompts[:greedy_rows], False), (prompts[greedy_rows:], True)]:
        if not len(rows):
            continue
        count = ActiveCount(torch.ones(1, 1, dtype=torch.bool, device=model.device))
        count.add = lambda active: None  # type: ignore[method-assign]  # nothing to count while writing
        with gated(model, adapter, bands, count) if bands is not None else nullcontext():
            out = model.generate(
                input_ids=rows,
                attention_mask=torch.ones_like(rows),
                max_new_tokens=tokens,
                do_sample=sample,
                temperature=1.0 if sample else None,
                top_p=1.0 if sample else None,
                top_k=0 if sample else None,
                eos_token_id=end_token,
                pad_token_id=end_token,
            )
        full = torch.full((len(rows), rows.shape[1] + tokens), end_token, device=rows.device, dtype=rows.dtype)
        full[:, : out.shape[1]] = out
        parts.append(full)
    return torch.cat(parts)


def corpus_batch(text: Int[Tensor, "batch seq"]) -> ReadBatch:
    """Real text without padding: every position that has a next token is read."""
    read = torch.ones_like(text, dtype=torch.bool)
    read[:, -1] = False
    return ReadBatch(text, torch.ones_like(text), read)


class RolloutStep(BaseModel):
    step: int
    kl: float
    active_share: float
    positions: int
    attention_kl: float | None = None


class RolloutValidation(BaseModel):
    step: int
    own_text_kl: float
    """On greedy text the current gate writes: the KL it meets when it generates."""
    intact_text_kl: float
    """On greedy text the intact model writes, the same text at every check."""
    attention_kl: float
    """Of the patterns on the intact model's text, at every real token."""
    active_share: float


@torch.no_grad()
def mean_kl(
    model: PreTrainedModel, adapter: ModelAdapter, bands: LearnedBands, batch: ReadBatch, micro_batch: int
) -> tuple[float, float, float]:
    """(KL per read position, active share, attention KL per real token)."""
    kl, attention, active, cells = 0.0, 0.0, 0.0, 0
    for chunk in micro_batches(batch, micro_batch):
        with recorded_patterns(model) as intact_patterns:
            intact = next_token_log_probs(model, chunk)
        count = ActiveCount(chunk.attention_mask.bool())
        with recorded_patterns(model) as patterns, gated(model, adapter, bands, count):
            kl += summed_kl(intact, next_token_log_probs(model, chunk))
        attention += float(summed_pattern_kl(intact_patterns, patterns, chunk.attention_mask))
        active, cells = active + float(count.active), cells + count.cells
    return kl / int(batch.read.sum()), active / cells, attention / int(batch.attention_mask.sum())


def rollout_window_eps(cfg: RolloutTraining, step: int) -> float:
    """The gradient window at `step`, in start widths: geometric from `eps_start` to `eps`, then `eps`."""
    if cfg.eps_start is None or cfg.eps_anneal_steps == 0:
        return cfg.eps
    progress = min(step / cfg.eps_anneal_steps, 1.0)
    return cfg.eps_start * (cfg.eps / cfg.eps_start) ** progress


def rollout_sparsity_weight(cfg: RolloutTraining, step: int) -> float:
    """The sparsity weight at `step`: linear from 0 over `sparsity_ramp_steps`, then `sparsity_weight`."""
    if cfg.sparsity_ramp_steps == 0:
        return cfg.sparsity_weight
    return cfg.sparsity_weight * min(step / cfg.sparsity_ramp_steps, 1.0)


def train_on_rollouts(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: LearnedBands,
    prompts: Prompts,
    validation: Prompts,
    end_token: int,
    cfg: RolloutTraining,
) -> tuple[list[RolloutStep], list[RolloutValidation]]:
    """Adam on the thresholds, with a warmup and a cosine decay. Prompts are used in order, and again from the start.

    With `writer_model` corpus, `prompts` are whole windows of `prompt_tokens + rollout_tokens`. `validation` always holds
    prompts of `prompt_tokens`, so every run is checked the same way.
    """
    model.requires_grad_(False)
    optimizer = torch.optim.Adam(bands.parameters(), lr=cfg.lr)
    steps: list[RolloutStep] = []
    checks: list[RolloutValidation] = []

    def written(rows: Prompts, by_gate: bool, greedy_rows: int) -> Int[Tensor, "prompt seq"]:
        return write_rollouts(model, adapter, bands if by_gate else None, rows, cfg.rollout_tokens, greedy_rows, end_token)

    intact_text = rollout_batch(written(validation, False, len(validation)), cfg.prompt_tokens, end_token)

    def validate(step: int) -> None:
        own_text = rollout_batch(written(validation, True, len(validation)), cfg.prompt_tokens, end_token)
        own_kl, share, _ = mean_kl(model, adapter, bands, own_text, cfg.micro_batch)
        intact_kl, _, attention_kl = mean_kl(model, adapter, bands, intact_text, cfg.micro_batch)
        checks.append(
            RolloutValidation(
                step=step, own_text_kl=own_kl, intact_text_kl=intact_kl, attention_kl=attention_kl, active_share=share
            )
        )
        print(
            f"[valid] step {step}: own text KL {own_kl:.4f}, intact text KL {intact_kl:.4f}, "
            f"attention KL {attention_kl:.4f}, active {share:.4f}",
            flush=True,
        )

    validate(0)
    per_refresh = cfg.batch_size * cfg.refresh_steps
    position = 0
    pool: Int[Tensor, "prompt seq"] | None = None
    for step in range(cfg.steps):
        turn = step % cfg.refresh_steps
        if turn == 0:
            index = torch.arange(position, position + per_refresh, device=prompts.device) % len(prompts)
            position += per_refresh
            pool = prompts[index]
            if cfg.writer_model != "corpus":
                pool = written(pool, cfg.writer_model == "gated", round(cfg.greedy_share * per_refresh))
            pool = pool[torch.randperm(per_refresh, device=pool.device)]
        rows = pool[turn * cfg.batch_size : (turn + 1) * cfg.batch_size]
        batch = corpus_batch(rows) if cfg.writer_model == "corpus" else rollout_batch(rows, cfg.prompt_tokens, end_token)
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * scheduled_lr_factor("cosine", step, cfg.steps, cfg.warmup_steps)
        bands.eps = rollout_window_eps(cfg, step)
        sparsity_weight = rollout_sparsity_weight(cfg, step)
        attention_kl = None
        if cfg.attention_weight:
            kl, share, attention_kl = backward_with_attention(
                model, adapter, bands, batch, sparsity_weight, cfg.attention_weight, cfg.micro_batch
            )
        else:
            _, kl, share = backward_batch(model, adapter, bands, batch, sparsity_weight, cfg.micro_batch)
        optimizer.step()
        bands.after_step()
        positions = int(batch.read.sum())
        steps.append(
            RolloutStep(step=step, kl=float(kl), active_share=float(share), positions=positions, attention_kl=attention_kl)
        )
        if step % cfg.log_every == 0:
            print(
                f"[train] step {step}: kl {steps[-1].kl:.4f}, active {steps[-1].active_share:.4f}, "
                f"eps {bands.eps:.3g}, weight {sparsity_weight:.3g}",
                flush=True,
            )
        if (step + 1) % cfg.validate_every == 0 or step + 1 == cfg.steps:
            validate(step + 1)
    return steps, checks
