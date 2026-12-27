"""Band thresholds per neuron, learned by gradient descent on a frozen model.

- A fixed percentile band (`poles`) gives every neuron the same active share. Here each neuron gets its own `lo` and `hi`.
- Loss per batch: KL(intact || ablated) per read position, plus `sparsity_weight` times the active share.
  - Active share: the fraction of (token, neuron) cells outside their band, over real tokens of the trained layers.
  - One weight gives one point of the frontier of active share against KL.
- Forward pass: the hard band test of `ablation.band_mask`, so a trained band scores the same in `scripts/ablation.py`.
- Backward pass: the band test is a step, so `lo` and `hi` get the JumpReLU straight-through estimate.
  - With `A = 1 - H(a - lo) * H(hi - a)` and `out = c + (a - c) * A`:
    `dA/dlo = +K((a - lo) / e) / e` where `a < hi`, and `dA/dhi = -K((a - hi) / e) / e` where `a > lo`.
  - `K` is a rectangle of width 1. `e` is `eps` times the neuron's start width, so it fits every neuron's scale.
  - The value `a` gets the gradient of the hard gate: `A`.
- Parameters are offsets in units of the start width: `lo = start_low + width * d_lo`, `hi = start_high + width * d_hi`.
- The replacement `c` is fixed per neuron (the median). `lo >= hi` means the neuron is never ablated.
- The model has no trainable weights, so the graph starts at the first trained layer.
- Several writers can be trained jointly (a list of `LearnedBands`, e.g. MLP and attention). Their hooks run in the
  same forward pass, and the active share counts every gated cell of every writer once.

Bounded pairs (`BandTraining.pairs > 0`, `MultiBandGate`):
- Each neuron also keeps values strictly inside any of its pairs. Everything inside the band and outside every pair is
  replaced. The kept set is a union, so a cell kept twice counts once in the active share.
- A pair is a center and a half-width in units of the start width. The half-width is clamped at 0 after every step.
  - At 0 the pair keeps nothing, but its kernel still sees the cells around its center, so it can reopen.
  - With raw endpoints, a pair whose ends crossed by more than half a kernel would get no gradient ever again.
- Union gradient: with `A = 1 - (1 - T) * prod_q (1 - I_q)`, a threshold only hears cells that nothing else keeps.
  - A tail threshold hears a cell only if no pair keeps it; a pair endpoint only if neither a tail nor another pair does.
  - A pair inside an open tail therefore gets no gradient (see docs/multi-interval-handoff.md).
- Start: pair k of n sits at a uniform random point of slice k of the band [start_low, start_high], drawn from
  `init_seed`, with a width of `pair_start_width` kernels.

Open start (`BandTraining.start_open`): every value is kept at step 0, so training starts from the intact model.
- The poles band still sets the unit of width, since an empty band has none.
- Without pairs, `lo` and `hi` both start at the replacement, and the replaced band grows outwards from there.
  - `lo` is held at or below the replacement and `hi` at or above it. A band that closes can then open again, where
    thresholds that crossed by more than half a kernel would get no gradient ever again.
- With pairs, the tails start at the poles band and the n pairs tile it, one per slice. Replaced gaps open as pairs shrink.

Attention term (`attention_weight`): adds KL(intact || gated) of every head's attention pattern, a mean over layers, heads
and real tokens. The output KL alone does not stop the heads from looking elsewhere.

Residual term (`residual_weight`): adds the FVU of the residual stream at a few checkpoint layers. See `ranges.residual_fvu`.
"""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import PreTrainedModel

from .ablation import Neurons, Poles, ReadBatch, band_mask, next_token_log_probs, pair_mask, replaced_mask
from .config import BandTraining, LrSchedule
from .models import ModelAdapter, hooks
from .residual_fvu import ResidualCheckpoints, recorded_residuals, residual_checkpoints

PerNeuron = Float[Tensor, " neuron"]
PerLayerNeuron = Float[Tensor, "layer neuron"]
PerPairNeuron = Float[Tensor, "pair neuron"]
PerPairLayerNeuron = Float[Tensor, "pair layer neuron"]

Pattern = Float[Tensor, "batch head query key"]

MIN_WIDTH = 1e-6
"""A neuron with a constant value has a start width of 0; the kernel divides by the width."""


class BandGate(torch.autograd.Function):
    """(`out`, `active`): the band ablation of `a`, and 1.0 where the value stays."""

    @staticmethod
    def forward(ctx, a: Neurons, low: PerNeuron, high: PerNeuron, replacement: PerNeuron, kernel_width: PerNeuron):
        in_band = band_mask(a, low, high)
        ctx.save_for_backward(a, low, high, replacement, kernel_width)
        return torch.where(in_band, replacement.to(a.dtype), a), (~in_band).float()

    @staticmethod
    def backward(ctx, grad_out: Neurons, grad_active: Neurons):
        a, low, high, replacement, kernel_width = ctx.saved_tensors
        value = a.float()
        active = ~band_mask(a, low, high)
        grad_gate = grad_out.float() * (value - replacement) + grad_active
        near_low = ((value - low).abs() < kernel_width / 2) & (value < high)
        near_high = ((value - high).abs() < kernel_width / 2) & (value > low)
        grad_low = (grad_gate * near_low).sum((0, 1)) / kernel_width
        grad_high = -(grad_gate * near_high).sum((0, 1)) / kernel_width
        return grad_out * active, grad_low, grad_high, None, None


def kernel_hits(
    value: Float[Tensor, "batch seq neuron"], threshold: PerNeuron, kernel_width: PerNeuron
) -> Bool[Tensor, "batch seq neuron"]:
    return (value - threshold).abs() < kernel_width / 2


class MultiBandGate(torch.autograd.Function):
    """`BandGate` plus bounded keep pairs. (`out`, `active`), with the union gradient of the module docstring."""

    @staticmethod
    def forward(
        ctx,
        a: Neurons,
        low: PerNeuron,
        high: PerNeuron,
        pairs_low: PerPairNeuron,
        pairs_high: PerPairNeuron,
        replacement: PerNeuron,
        kernel_width: PerNeuron,
    ):
        replaced = replaced_mask(a, low, high, pairs_low, pairs_high)
        ctx.save_for_backward(a, low, high, pairs_low, pairs_high, replacement, kernel_width)
        return torch.where(replaced, replacement.to(a.dtype), a), (~replaced).float()

    @staticmethod
    def backward(ctx, grad_out: Neurons, grad_active: Neurons):
        a, low, high, pairs_low, pairs_high, replacement, kernel_width = ctx.saved_tensors
        value = a.float()
        in_band = band_mask(a, low, high)
        inside = [pair_mask(a, pair_low, pair_high) for pair_low, pair_high in zip(pairs_low, pairs_high)]
        pairs_keeping = torch.zeros_like(a, dtype=torch.uint8)
        for keeps in inside:
            pairs_keeping += keeps
        active = ~(in_band & (pairs_keeping == 0))
        grad_gate = grad_out.float() * (value - replacement) + grad_active

        no_pair = pairs_keeping == 0
        near_low = kernel_hits(value, low, kernel_width) & (value < high) & no_pair
        near_high = kernel_hits(value, high, kernel_width) & (value > low) & no_pair
        grad_low = (grad_gate * near_low).sum((0, 1)) / kernel_width
        grad_high = -(grad_gate * near_high).sum((0, 1)) / kernel_width

        grad_pairs_low = torch.zeros_like(pairs_low)
        grad_pairs_high = torch.zeros_like(pairs_high)
        for p, keeps in enumerate(inside):
            alone = in_band & (pairs_keeping - keeps.to(torch.uint8) == 0)
            near_pair_low = kernel_hits(value, pairs_low[p], kernel_width) & (value < pairs_high[p]) & alone
            near_pair_high = kernel_hits(value, pairs_high[p], kernel_width) & (value > pairs_low[p]) & alone
            grad_pairs_low[p] = -(grad_gate * near_pair_low).sum((0, 1)) / kernel_width
            grad_pairs_high[p] = (grad_gate * near_pair_high).sum((0, 1)) / kernel_width
        return grad_out * active, grad_low, grad_high, grad_pairs_low, grad_pairs_high, None, None


def pair_start_centers(pairs: int, shape: torch.Size, init_seed: int) -> PerPairLayerNeuron:
    """One center per slice of the band, in units of the start width above `start_low`: (k + U(0, 1)) / pairs."""
    generator = torch.Generator().manual_seed(init_seed)
    jitter = torch.rand((pairs, *shape), generator=generator)
    slices = torch.arange(pairs, dtype=torch.float32).view(pairs, *([1] * len(shape)))
    return (slices + jitter) / pairs


def tiling_centers(pairs: int, shape: torch.Size) -> PerPairLayerNeuron:
    """The middle of each of `pairs` equal slices of the band, in units of the start width above `start_low`."""
    middles = (torch.arange(pairs, dtype=torch.float32) + 0.5) / pairs
    return middles.view(pairs, *([1] * len(shape))).expand(pairs, *shape).clone()


class LearnedBands(nn.Module):
    """The trainable thresholds of `layers`, plus `pairs` bounded keep ranges.

    They start at the band of `poles`, or with every value kept if `start_open` (module docstring).
    """

    def __init__(
        self,
        poles: Poles,
        layers: list[int],
        eps: float,
        pairs: int = 0,
        pair_start_width: float = 1.0,
        init_seed: int = 0,
        start_open: bool = False,
    ):
        super().__init__()
        rows = [poles.row(layer) for layer in layers]
        self.layers = layers
        self.writer = poles.writer
        self.register_buffer("start_low", poles.low[rows].float().clone())
        self.register_buffer("start_high", poles.high[rows].float().clone())
        self.register_buffer("replacement", poles.replacement[rows].float().clone())
        self.register_buffer("width", (self.start_high - self.start_low).clamp(min=MIN_WIDTH))
        self.grows_from_replacement = start_open and pairs == 0
        if self.grows_from_replacement:
            self.start_low = self.replacement.clone()
            self.start_high = self.replacement.clone()
        self.eps = eps
        self.d_lo = nn.Parameter(torch.zeros_like(self.start_low))
        self.d_hi = nn.Parameter(torch.zeros_like(self.start_high))
        self.pairs = pairs
        if pairs:
            shape = self.start_low.shape
            centers = tiling_centers(pairs, shape) if start_open else pair_start_centers(pairs, shape, init_seed)
            half_width = 0.5 / pairs if start_open else pair_start_width * eps / 2
            self.pair_center = nn.Parameter(centers)
            self.pair_half = nn.Parameter(torch.full_like(self.pair_center, half_width))
            self.register_buffer("closed_once", torch.zeros_like(self.pair_center, dtype=torch.bool))
            self.register_buffer("reopened", torch.zeros_like(self.pair_center, dtype=torch.bool))

    def pairs_low(self) -> PerPairLayerNeuron:
        return self.start_low + self.width * (self.pair_center - self.pair_half)

    def pairs_high(self) -> PerPairLayerNeuron:
        return self.start_low + self.width * (self.pair_center + self.pair_half)

    @torch.no_grad()
    def after_step(self) -> None:
        """Clamp half-widths at 0, and note which pairs closed and which came back afterwards.

        A band grown from the replacement is clamped to keep containing it.
        """
        if self.grows_from_replacement:
            self.d_lo.clamp_(max=0)
            self.d_hi.clamp_(min=0)
        if not self.pairs:
            return
        self.pair_half.clamp_(min=0)
        closed = self.pair_half == 0
        self.reopened |= self.closed_once & ~closed
        self.closed_once |= closed

    def closed_pair_share(self) -> float | None:
        return float((self.pair_half == 0).float().mean()) if self.pairs else None

    def low(self) -> PerLayerNeuron:
        return self.start_low + self.width * self.d_lo

    def high(self) -> PerLayerNeuron:
        return self.start_high + self.width * self.d_hi

    def gate(self, a: Neurons, row: int) -> tuple[Neurons, Neurons]:
        kernel_width = self.eps * self.width[row]
        if not self.pairs:
            return BandGate.apply(a, self.low()[row], self.high()[row], self.replacement[row], kernel_width)
        return MultiBandGate.apply(
            a,
            self.low()[row],
            self.high()[row],
            self.pairs_low()[:, row],
            self.pairs_high()[:, row],
            self.replacement[row],
            kernel_width,
        )


class ActiveCount:
    """The active cells of one training pass, at real tokens, with the gate's gradient."""

    def __init__(self, tokens: Bool[Tensor, "batch seq"]):
        self.tokens = tokens
        self.active: Float[Tensor, ""] | float = 0.0
        self.cells = 0

    def add(self, active: Neurons) -> None:
        self.active = self.active + (active * self.tokens[..., None]).sum()
        self.cells += int(self.tokens.sum()) * active.shape[-1]

    def share(self) -> Float[Tensor, ""]:
        return self.active / self.cells


BandsOrWriters = LearnedBands | list[LearnedBands]


def as_writers(bands: BandsOrWriters) -> list[LearnedBands]:
    """One `LearnedBands` per gated writer."""
    return bands if isinstance(bands, list) else [bands]


def gated_cells_per_token(bands: BandsOrWriters) -> int:
    """Cells one token contributes to the active share: every unit of every trained layer of every writer."""
    return sum(b.start_low.shape[-1] * len(b.layers) for b in as_writers(bands))


@contextmanager
def gated(model: PreTrainedModel, adapter: ModelAdapter, bands: BandsOrWriters, count: ActiveCount) -> Iterator[None]:
    def hook(writer_bands: LearnedBands, row: int):
        def replace(_module, args):
            out, active = writer_bands.gate(args[0], row)
            count.add(active)
            return (out,)

        return replace

    handles = [
        adapter.writer_projection(model, layer, b.writer).register_forward_pre_hook(hook(b, row))
        for b in as_writers(bands)
        for row, layer in enumerate(b.layers)
    ]
    with hooks(handles):
        yield


class Step(BaseModel):
    step: int
    positions: int
    kl: float
    active_share: float
    loss: float
    closed_pairs: float | None = None
    """Share of pairs at half-width 0 after this step."""
    sparsity_weight: float | None = None
    """The weight this step used, after any ramp."""
    attention_kl: float | None = None
    residual_fvu: list[float] | None = None
    """One value per checkpoint layer, in the order of `residual_layers`."""


def batch_loss(
    model: PreTrainedModel, adapter: ModelAdapter, bands: BandsOrWriters, batch: ReadBatch, sparsity_weight: float
) -> tuple[Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""]]:
    """(loss, KL per read position, active share)."""
    with torch.no_grad():
        intact = next_token_log_probs(model, batch)
    count = ActiveCount(batch.attention_mask.bool())
    with gated(model, adapter, bands, count):
        ablated = next_token_log_probs(model, batch)
    kl = F.kl_div(ablated, intact, log_target=True, reduction="sum") / len(intact)
    share = count.share()
    return kl + sparsity_weight * share, kl, share


def micro_batches(batch: ReadBatch, size: int) -> list[ReadBatch]:
    return [ReadBatch(*(t[start : start + size] for t in batch)) for start in range(0, len(batch.input_ids), size)]


def backward_batch(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: BandsOrWriters,
    batch: ReadBatch,
    sparsity_weight: float,
    micro_batch: int | None = None,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""]]:
    """Accumulate the gradient of `batch_loss` into the thresholds and return (loss, KL, active share), detached.

    With `micro_batch`, the rows run in chunks to save memory. Each chunk's summed KL is divided by the whole batch's
    read positions and its active cells by the whole batch's cells. Both terms are sums, so the chunks add up to the
    loss and gradient of the full batch, up to floating-point order.
    """
    if micro_batch is None or micro_batch >= len(batch.input_ids):
        loss, kl, share = batch_loss(model, adapter, bands, batch, sparsity_weight)
        loss.backward()
        return loss.detach(), kl.detach(), share.detach()

    positions = int(batch.read.sum())
    cells = int(batch.attention_mask.sum()) * gated_cells_per_token(bands)
    kl_total, active_total = 0.0, 0.0
    for chunk in micro_batches(batch, micro_batch):
        if not chunk.read.any():
            continue
        with torch.no_grad():
            intact = next_token_log_probs(model, chunk)
        count = ActiveCount(chunk.attention_mask.bool())
        with gated(model, adapter, bands, count):
            ablated = next_token_log_probs(model, chunk)
        kl_sum = F.kl_div(ablated, intact, log_target=True, reduction="sum")
        (kl_sum / positions + sparsity_weight * count.active / cells).backward()
        kl_total += float(kl_sum.detach())
        active_total += float(count.active.detach()) if torch.is_tensor(count.active) else count.active
        del intact, ablated
    kl, share = torch.tensor(kl_total / positions), torch.tensor(active_total / cells)
    return kl + sparsity_weight * share, kl, share


@contextmanager
def recorded_patterns(model: PreTrainedModel) -> Iterator[list[Pattern]]:
    """Every layer's attention weights, in layer order. Only the eager implementation returns them."""
    before = model.config._attn_implementation
    patterns: list[Pattern] = []
    model.set_attn_implementation("eager")
    try:
        with hooks([layer.self_attn.register_forward_hook(lambda _m, _a, out: patterns.append(out[1])) for layer in model.model.layers]):
            yield patterns
    finally:
        model.set_attn_implementation(before)


def summed_pattern_kl(intact: list[Pattern], other: list[Pattern], tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, ""]:
    """KL(intact || other) of the patterns, averaged over layers and heads and summed over real query tokens."""
    tiny = 1e-20
    total = torch.zeros((), device=tokens.device)
    for p, q in zip(intact, other, strict=True):
        kl = (p * (p.clamp_min(tiny).log() - q.clamp_min(tiny).log())).sum(-1)
        total = total + (kl.mean(1) * tokens).sum()
    return total / len(intact)


def backward_with_attention(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: BandsOrWriters,
    batch: ReadBatch,
    sparsity_weight: float,
    attention_weight: float,
    micro_batch: int | None = None,
) -> tuple[float, float, float]:
    """`backward_batch` with the attention term added. Returns (output KL, active share, attention KL)."""
    positions, tokens = int(batch.read.sum()), int(batch.attention_mask.sum())
    cells = tokens * gated_cells_per_token(bands)
    kl, active, attention = 0.0, 0.0, 0.0
    for chunk in micro_batches(batch, micro_batch or len(batch.input_ids)):
        with torch.no_grad(), recorded_patterns(model) as intact_patterns:
            intact = next_token_log_probs(model, chunk)
        count = ActiveCount(chunk.attention_mask.bool())
        with recorded_patterns(model) as patterns, gated(model, adapter, bands, count):
            ablated = next_token_log_probs(model, chunk)
        kl_sum = F.kl_div(ablated, intact, log_target=True, reduction="sum")
        attention_sum = summed_pattern_kl(intact_patterns, patterns, chunk.attention_mask)
        loss = kl_sum / positions + sparsity_weight * count.active / cells + attention_weight * attention_sum / tokens
        loss.backward()
        kl, active, attention = kl + float(kl_sum.detach()), active + float(count.active.detach()), attention + float(attention_sum.detach())
        del intact, ablated, intact_patterns, patterns, loss, kl_sum, attention_sum
    return kl / positions, active / cells, attention / tokens


def backward_with_residual(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: BandsOrWriters,
    batch: ReadBatch,
    sparsity_weight: float,
    residual_weight: float,
    checkpoints: ResidualCheckpoints,
    micro_batch: int | None = None,
) -> tuple[float, float, list[float]]:
    """`backward_batch` with the residual term added. Returns (output KL, active share, FVU per checkpoint)."""
    positions, tokens = int(batch.read.sum()), int(batch.attention_mask.sum())
    cells = tokens * gated_cells_per_token(bands)
    compared = checkpoints.compared_tokens(batch)
    kl, active, fvu = 0.0, 0.0, torch.zeros(len(checkpoints.layers))
    for chunk in micro_batches(batch, micro_batch or len(batch.input_ids)):
        with torch.no_grad(), recorded_residuals(model, checkpoints.layers) as intact_residuals:
            intact = next_token_log_probs(model, chunk)
        count = ActiveCount(chunk.attention_mask.bool())
        with recorded_residuals(model, checkpoints.layers) as residuals, gated(model, adapter, bands, count):
            ablated = next_token_log_probs(model, chunk)
        kl_sum = F.kl_div(ablated, intact, log_target=True, reduction="sum")
        chunk_fvu = checkpoints.summed_fvu(intact_residuals, residuals, chunk) / compared
        loss = kl_sum / positions + sparsity_weight * count.active / cells + residual_weight * chunk_fvu.mean()
        loss.backward()
        kl, active, fvu = kl + float(kl_sum.detach()), active + float(count.active.detach()), fvu + chunk_fvu.detach().cpu()
        del intact, ablated, intact_residuals, residuals, loss, kl_sum, chunk_fvu
    return kl / positions, active / cells, fvu.tolist()


def lr_factor(schedule: LrSchedule, step: int, total: int) -> float:
    """The share of the base lr at `step` of `total` steps.

    - constant: 1 throughout.
    - linear: from 1 down to 0 at the last step.
    - cosine: from 1 down to 0 at the last step, along half a cosine.
    - Why decay: Adam moves a threshold by about lr per step even on a noise gradient, so the last steps set how far
      a threshold on flat KL drifts from where the signal put it (`goodfire-learned-thresholds-seeds`).
    """
    progress = step / max(total - 1, 1)
    match schedule:
        case "constant":
            return 1.0
        case "linear":
            return 1.0 - progress
        case "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))


def scheduled_lr_factor(schedule: LrSchedule, batch: int, total: int, warmup: int) -> float:
    """The share of the base lr at `batch` of `total`: linear warmup over `warmup` batches, then `schedule`.

    With `warmup` 0 this is `lr_factor(schedule, batch, total)`.
    """
    if batch < warmup:
        return (batch + 1) / warmup
    return lr_factor(schedule, batch - warmup, total - warmup)


def window_eps(cfg: BandTraining, batch: int, batches_per_epoch: int) -> float:
    """The gradient window at `batch`, in start widths: geometric from `eps_start` to `eps`, then `eps`."""
    anneal = round(cfg.eps_anneal_epochs * batches_per_epoch)
    if cfg.eps_start is None or anneal == 0:
        return cfg.eps
    progress = min(batch / anneal, 1.0)
    return cfg.eps_start * (cfg.eps / cfg.eps_start) ** progress


def ramped_sparsity_weight(cfg: BandTraining, batch: int, batches_per_epoch: int) -> float:
    """The sparsity weight at `batch`: linear from 0 to `sparsity_weight` over the ramp, then constant."""
    ramp = round(cfg.sparsity_ramp_epochs * batches_per_epoch)
    return cfg.sparsity_weight if ramp == 0 else cfg.sparsity_weight * min(batch / ramp, 1.0)


def train(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    bands: BandsOrWriters,
    batches: list[ReadBatch],
    cfg: BandTraining,
    after_epoch: Callable[[int], None] | None = None,
) -> list[Step]:
    """Adam on the thresholds. One `Step` is logged per batch.

    - The lr, the gradient window and the sparsity weight are set from the batch index at each optimizer step.
    - `after_epoch` is called with the number of finished epochs.
    - In the first `early_epochs` epochs (counted in batches, so 1.5 is allowed), `early_batches` batches are averaged
      into one optimizer step: a less noisy gradient while the thresholds make their first, largest moves.
    - With the defaults (no warmup, no window annealing, one batch per step) this is plain per-batch Adam on
      `lr_factor(schedule, step, total)`.
    """
    model.requires_grad_(False)
    writers = as_writers(bands)
    parameters = [p for b in writers for p in b.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr)
    total = cfg.epochs * len(batches)
    warmup = round(cfg.warmup_epochs * len(batches))
    checkpoints = residual_checkpoints(model, batches, cfg.residual_layers) if cfg.residual_weight else None
    early_steps = round(cfg.early_epochs * len(batches))
    steps = []
    pending = 0
    for epoch in range(cfg.epochs):
        for index, batch in enumerate(batches):
            group = cfg.early_batches if len(steps) < early_steps else 1
            if pending == 0:
                optimizer.zero_grad()
                for param_group in optimizer.param_groups:
                    param_group["lr"] = cfg.lr * scheduled_lr_factor(cfg.schedule, len(steps), total, warmup)
                for b in writers:
                    b.eps = window_eps(cfg, len(steps), len(batches))
                sparsity_weight = ramped_sparsity_weight(cfg, len(steps), len(batches))
            attention_kl, residual_fvu = None, None
            if checkpoints is not None:
                kl, share, residual_fvu = backward_with_residual(
                    model, adapter, bands, batch, sparsity_weight, cfg.residual_weight, checkpoints, cfg.micro_batch
                )
                loss = kl + sparsity_weight * share + cfg.residual_weight * sum(residual_fvu) / len(residual_fvu)
            elif cfg.attention_weight:
                kl, share, attention_kl = backward_with_attention(
                    model, adapter, bands, batch, sparsity_weight, cfg.attention_weight, cfg.micro_batch
                )
                loss = kl + sparsity_weight * share + cfg.attention_weight * attention_kl
            else:
                loss, kl, share = (float(x) for x in backward_batch(model, adapter, bands, batch, sparsity_weight, cfg.micro_batch))
            pending += 1
            if pending >= group or index == len(batches) - 1:  # >=: a group cut short when the early phase ends mid-group
                if pending > 1:
                    for p in parameters:
                        if p.grad is not None:
                            p.grad /= pending
                optimizer.step()
                for b in writers:
                    b.after_step()
                pending = 0
            steps.append(
                Step(
                    step=len(steps),
                    positions=int(batch.read.sum()),
                    kl=kl,
                    active_share=share,
                    loss=loss,
                    attention_kl=attention_kl,
                    residual_fvu=residual_fvu,
                    closed_pairs=writers[0].closed_pair_share(),
                    sparsity_weight=sparsity_weight,
                )
            )
            if steps[-1].step % cfg.log_every == 0:
                step = steps[-1]
                print(
                    f"[train] epoch {epoch} step {step.step}: kl {step.kl:.4f}, active {step.active_share:.4f}, "
                    f"loss {step.loss:.4f}, closed pairs {step.closed_pairs}, eps {writers[0].eps:.3g}, "
                    f"lr {optimizer.param_groups[0]['lr']:.3g}, weight {step.sparsity_weight:.3g}, attention KL {step.attention_kl}, "
                    f"residual FVU {step.residual_fvu and [round(x, 4) for x in step.residual_fvu]}",
                    flush=True,  # long runs log to a file; without a flush nothing shows until the run ends
                )
        if after_epoch is not None:
            after_epoch(epoch + 1)
    return steps


class LayerBands(BaseModel):
    """How the trained thresholds of one layer moved, in units of each neuron's start width."""

    layer: int
    never_ablated: int
    """Neurons with `lo >= hi`."""
    low_offset_quantiles: dict[str, float]
    high_offset_quantiles: dict[str, float]
    """Positive `d_lo` narrows the band from below; positive `d_hi` widens it above."""
    closed_pairs: float | None = None
    reopened_pairs: float | None = None
    """Share of pairs that closed at some step and were open at the end."""
    pair_width_quantiles: dict[str, float] | None = None
    """Full pair widths in units of the start width."""


SUMMARY_QUANTILES = [0.01, 0.1, 0.5, 0.9, 0.99]


def offset_quantiles(offsets: PerNeuron) -> dict[str, float]:
    values = offsets.float().quantile(torch.tensor(SUMMARY_QUANTILES, device=offsets.device))
    return {f"p{round(q * 100):g}": float(v) for q, v in zip(SUMMARY_QUANTILES, values)}


def pair_summary(bands: LearnedBands, row: int) -> dict:
    half = bands.pair_half[:, row]
    return {
        "closed_pairs": float((half == 0).float().mean()),
        "reopened_pairs": float((bands.reopened[:, row] & (half > 0)).float().mean()),
        "pair_width_quantiles": offset_quantiles((2 * half).flatten()),
    }


@torch.no_grad()
def summary(bands: LearnedBands) -> list[LayerBands]:
    never = bands.low() >= bands.high()
    return [
        LayerBands(
            layer=layer,
            never_ablated=int(never[row].sum()),
            low_offset_quantiles=offset_quantiles(bands.d_lo[row]),
            high_offset_quantiles=offset_quantiles(bands.d_hi[row]),
            **(pair_summary(bands, row) if bands.pairs else {}),
        )
        for row, layer in enumerate(bands.layers)
    ]


@torch.no_grad()
def save_thresholds(bands: LearnedBands, path: Path) -> None:
    """In the format of a poles run, so `ablation.load_poles` reads `lo`, `hi` and `replacement` from it.

    With pairs, also `pair_lo` and `pair_hi` as [pair, layer, neuron], which `load_poles` picks up on its own.
    """
    tensors = {
        "layers": torch.tensor(bands.layers),
        "lo": bands.low(),
        "hi": bands.high(),
        "replacement": bands.replacement,
        "start_lo": bands.start_low,
        "start_hi": bands.start_high,
    }
    if bands.pairs:
        tensors |= {
            "pair_lo": bands.pairs_low(),
            "pair_hi": bands.pairs_high(),
            "pair_center": bands.pair_center,
            "pair_half": bands.pair_half,
        }
    save_file({name: t.detach().cpu().contiguous() for name, t in tensors.items()}, str(path), metadata={"writer": bands.writer})
