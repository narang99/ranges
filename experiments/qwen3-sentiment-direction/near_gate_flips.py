"""How few values near their gate does it take to move the model? Output KL against k tipped neurons per token.

    python experiments/qwen3-sentiment-direction/near_gate_flips.py --config <benchmarks yaml> --out <json>

- Score: distance of a neuron's value to its nearest learned threshold, in the neuron's width (p95 - p5).
- For each token, the k chosen neurons over all layers are tipped, all in one forward pass:
  - gated model: a kept value becomes the median (`close`), a replaced value gets its real value back (`open`).
    `tip` takes the closest k of both kinds. `open` repairs the model and `close` damages it, so they are also run apart.
  - intact model: there is no gate, so the chosen values are set to the median.
- Choices are made on an untouched pass over the same text, then applied in a second pass.
- Which k values:
  - `near`: the closest to a threshold. `random`: any of the same pool.
  - `matched`: other values with the same write size, |value - median| x the norm of the neuron's output weights. A
    tipped value jumps all the way to its median, so near values are not small changes. This control separates
    closeness to the gate from the size of the jump.
- KL is measured against the same model without tipping, and for the gated model also against the intact model.
- Every pass has the same shape, so rounding is identical and k = 0 gives exactly 0.
- `rounding`: the same text run as a batch of two, nothing tipped. Only rounding differs, so it is the noise floor.
- The first token is left alone and not scored: its activations are far larger than all others.
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from heldout_kl import MIX_CORPORA
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

from ranges.config import BenchmarkRunConfig, TextSample, load_run_config
from ranges.poles import collect_windows
from ranges.models import adapter_for

GATE_ARM, WIDTH_ARM = "open two-threshold", "p5/p95"
COUNTS = [1, 10, 100, 1000, 10000]
CHOICES = ["near", "random", "matched"]
MATCH_OFFSET = 20  # `matched` takes the neighbour this many places away when the pool is sorted by write size


class FlipRunner:
    def __init__(self, cfg: BenchmarkRunConfig):
        self.adapter = adapter_for(cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        gate = load_file(next(b for b in cfg.bands if b.name == GATE_ARM).thresholds, device="cuda")
        poles = load_file(next(b for b in cfg.bands if b.name == WIDTH_ARM).thresholds, device="cuda")
        assert torch.equal(gate["layers"], poles["layers"])
        self.layers = gate["layers"].tolist()
        self.low, self.high, self.median = gate["lo"], gate["hi"], gate["replacement"]
        self.width = poles["p95"] - poles["p5"]
        self.write_norm = torch.stack([self.projection(layer).weight.norm(dim=0) for layer in self.layers])

    def projection(self, layer: int):
        return self.adapter.writer_projection(self.model, layer, "mlp")

    @contextmanager
    def edited(self, gated: bool, tipped: Bool[Tensor, "token layer neuron"] | None, record: list | None) -> Iterator[None]:
        def hook_for(row: int):
            def hook(_module, args):
                values = args[0]
                if record is not None:
                    record.append(values[0])
                closed = (values > self.low[row]) & (values < self.high[row]) if gated else torch.zeros_like(values, dtype=torch.bool)
                if tipped is not None:
                    closed = closed ^ tipped[:, row]
                return (torch.where(closed, self.median[row], values),)

            return hook

        handles = [self.projection(layer).register_forward_pre_hook(hook_for(row)) for row, layer in enumerate(self.layers)]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def log_probs(self, ids: Int[Tensor, "1 token"], gated: bool, tipped=None, record=None) -> Float[Tensor, "token vocab"]:
        with self.edited(gated, tipped, record):
            return self.model(input_ids=ids, use_cache=False).logits[0].float().log_softmax(-1)


def kl(reference: Float[Tensor, "token vocab"], other: Float[Tensor, "token vocab"]) -> float:
    return float((reference.exp() * (reference - other)).sum(-1)[1:].mean())


def choose(choice: str, k: int, pool: Bool[Tensor, "token value"], distance: Float[Tensor, "token value"], size: Float[Tensor, "token value"]) -> Int[Tensor, "token k"]:
    near = distance.masked_fill(~pool, torch.inf).topk(k, dim=-1, largest=False).indices
    if choice == "near":
        return near
    if choice == "random":
        return torch.rand_like(distance).masked_fill(~pool, torch.inf).topk(k, dim=-1, largest=False).indices
    order = size.masked_fill(~pool, torch.inf).argsort(dim=-1)
    place = torch.empty_like(order).scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
    mine = place.gather(-1, near)
    last = pool.sum(-1, keepdim=True) - 1
    neighbour = torch.where(mine + MATCH_OFFSET <= last, mine + MATCH_OFFSET, mine - MATCH_OFFSET)
    return order.gather(-1, neighbour)


@torch.no_grad()
def window_rows(run: FlipRunner, ids: Int[Tensor, "1 token"]) -> Iterator[dict]:
    intact_values: list[Tensor] = []
    gated_values: list[Tensor] = []
    intact = run.log_probs(ids, False, record=intact_values)
    gated = run.log_probs(ids, True, record=gated_values)
    assert kl(gated, run.log_probs(ids, True, tipped=torch.zeros(ids.shape[1], *run.low.shape, dtype=torch.bool, device="cuda"))) == 0
    yield dict(model="gated", pool="none", choice="none", k=0, kl=0.0, kl_intact=kl(intact, gated))
    pair = ids.repeat(2, 1)
    for model, base in (("gated", gated), ("intact", intact)):
        output = run.log_probs(pair, model == "gated")
        yield dict(model=model, pool="none", choice="rounding", k=0, kl=kl(base, output), kl_intact=kl(intact, output))
    for model, recorded, base in (("gated", gated_values, gated), ("intact", intact_values, intact)):
        values = torch.stack(recorded, dim=1)  # token layer neuron
        distance = (torch.minimum((values - run.low).abs(), (values - run.high).abs()) / run.width).flatten(1)
        size = ((values - run.median).abs() * run.write_norm).flatten(1)
        usable = (run.width > 0).expand_as(values).flatten(1)
        closed = ((values > run.low) & (values < run.high)).flatten(1)
        pools = dict(tip=usable, close=usable & ~closed, open=usable & closed) if model == "gated" else dict(set_to_median=usable)
        for pool_name, pool in pools.items():
            for k in COUNTS:
                near = None
                for choice in CHOICES:
                    picked = choose(choice, k, pool, distance, size)
                    near = picked if choice == "near" else near
                    tipped = torch.zeros_like(pool).scatter_(-1, picked, True) & pool  # a pool smaller than k is tipped whole
                    tipped[0] = False
                    output = run.log_probs(ids, model == "gated", tipped=tipped.view_as(values))
                    yield dict(
                        model=model, pool=pool_name, choice=choice, k=k, kl=kl(base, output), kl_intact=kl(intact, output),
                        distance=float(distance.gather(-1, picked)[1:].median()), size=float(size.gather(-1, picked)[1:].mean()),
                        overlap_near=float(torch.zeros_like(pool).scatter_(-1, near, True).gather(-1, picked)[1:].float().mean()),
                    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=12, help="Windows per text")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    run = FlipRunner(load_run_config(BenchmarkRunConfig, ["--config", str(args.config)]))
    rows = []
    for name, corpus in MIX_CORPORA.items():
        windows = [w for w in collect_windows(TextSample(corpora=[corpus], batch_size=1), run.tokenizer) if len(w) >= 64][: args.windows]
        for index, window in enumerate(windows):
            rows += [dict(text=name, window=index, **r) for r in window_rows(run, torch.tensor(window, device="cuda")[None])]
        print(f"[text] {name}: {len(windows)} windows", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(neurons=int(run.low.numel()), rows=rows)) + "\n")
    print(f"[gate] neurons {run.low.numel()}, KL gated vs intact {np.mean([r['kl_intact'] for r in rows if r['choice'] == 'none']):.4f}")
    for model in ("gated", "intact"):
        print(f"[{model} rounding only] KL {np.mean([r['kl'] for r in rows if r['choice'] == 'rounding' and r['model'] == model]):.6f}")
    for model, pool in dict.fromkeys((r["model"], r["pool"]) for r in rows if r["k"]):
        for k in COUNTS:
            cells = []
            for choice in CHOICES:
                mine = [r for r in rows if (r["model"], r["pool"], r["choice"], r["k"]) == (model, pool, choice, k)]
                mean = lambda key: np.mean([r[key] for r in mine])
                cells.append(f"{choice} KL {mean('kl'):.4f} (to intact {mean('kl_intact'):.4f}, dist {mean('distance'):.3f}, size {mean('size'):.3f}, overlap {mean('overlap_near'):.2f})")
            print(f"[{model} {pool}] k={k}: " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
