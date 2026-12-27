"""Eval scores after dropping a few random MLP neurons, in the intact and in the gated model.

    python experiments/qwen3-sentiment-direction/drop_random_neurons.py --config <benchmarks yaml> --benchmark arc_easy \\
        --model gated --counts 1 10 100 --draws 3 --batch-size 64 --out <json>

- A draw picks k neurons at random over all layers and drops the same ones at every token: they are set to their median,
  the value the gate itself uses. Within a draw the sets are nested, so k = 10 contains the neuron of k = 1.
- In the gated model a dropped neuron only changes the tokens where the gate would have kept it.
- Every run has the same batches, so rounding is identical and k = 0 is an exact baseline.
- `rounding`: k = 0 with another batch size. Only rounding differs, so its flips are the noise floor.
- Flips are items that change between right and wrong against k = 0. Totals can hold while many items flip.
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from jaxtyping import Bool
from safetensors.torch import load_file
from torch import Tensor

from ranges.benchmarks import benchmark_for
from ranges.config import BenchmarkRunConfig, load_run_config
from ranges.models import adapter_for

GATE_ARM = "open two-threshold"
METRICS = {"arc_easy": "acc", "gsm8k": "flexible"}


def set_batch_size(bench, batch_size: int) -> None:
    settings = "sample" if hasattr(bench, "sample") else "cfg"  # multiple choice and generation name it differently
    setattr(bench, settings, getattr(bench, settings).model_copy(update={"batch_size": batch_size}))


@contextmanager
def edited(model, adapter, gate: dict[str, Tensor], gated: bool, dropped: Bool[Tensor, "layer neuron"]) -> Iterator[None]:
    def hook_for(row: int):
        def hook(_module, args):
            values = args[0]
            replaced = dropped[row]
            if gated:
                replaced = replaced | ((values > gate["lo"][row]) & (values < gate["hi"][row]))
            return (torch.where(replaced, gate["replacement"][row], values),)

        return hook

    handles = [adapter.writer_projection(model, layer, "mlp").register_forward_pre_hook(hook_for(row)) for row, layer in enumerate(gate["layers"].tolist())]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def random_drop(k: int, draw: int, shape: torch.Size) -> Bool[Tensor, "layer neuron"]:
    order = torch.randperm(shape.numel(), generator=torch.Generator().manual_seed(draw))
    dropped = torch.zeros(shape.numel(), dtype=torch.bool)
    dropped[order[:k]] = True
    return dropped.view(shape).cuda()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmark", choices=list(METRICS), required=True)
    parser.add_argument("--model", choices=["intact", "gated"], required=True)
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_run_config(BenchmarkRunConfig, ["--config", str(args.config)])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    gate = load_file(next(b for b in cfg.bands if b.name == GATE_ARM).thresholds, device="cuda")
    bench = next(b for b in map(benchmark_for, cfg.benchmarks) if b.name == args.benchmark)
    bench.prepare(tokenizer)
    metric, runs, baseline = METRICS[args.benchmark], [], None
    plan = [("baseline", 0, 0, args.batch_size), ("rounding", 0, 0, args.batch_size // 2)]
    plan += [("drop", k, draw, args.batch_size) for draw in range(args.draws) for k in args.counts]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for kind, k, draw, batch_size in plan:
        set_batch_size(bench, batch_size)
        with edited(model, adapter, gate, args.model == "gated", random_drop(k, draw, gate["lo"].shape)):
            result = bench.evaluate(model, tokenizer)
        right = result.metrics[metric]
        baseline = right if baseline is None else baseline
        flips = sum(a != b for a, b in zip(baseline, right, strict=True))
        runs.append(dict(kind=kind, k=k, draw=draw, batch_size=batch_size, right=right, samples=result.samples))
        args.out.write_text(json.dumps(dict(benchmark=args.benchmark, model=args.model, metric=metric, runs=runs)) + "\n")
        print(f"[{args.benchmark} {args.model}] {kind} k={k} draw={draw}: {100 * sum(right) / len(right):.1f}% flips {flips}/{len(right)}", flush=True)


if __name__ == "__main__":
    main()
