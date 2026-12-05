"""Compare intact and band-ablated models on the same benchmark items."""

import json
import sys

import torch

from ranges.ablation import configured_ablations
from ranges.benchmarks import benchmark_for
from ranges.benchmarks.stats import paired_change
from ranges.config import BenchmarkRunConfig, load_run_config
from ranges.models import adapter_for


@torch.no_grad()
def main() -> None:
    cfg = load_run_config(BenchmarkRunConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    arms = configured_ablations(cfg, model)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.result_dir / "benchmarks.json"
    out = {"config": cfg.model_dump(mode="json"), "benchmarks": {}}

    for spec in cfg.benchmarks:
        bench = benchmark_for(spec)
        bench.prepare(tokenizer)
        intact = bench.evaluate(model, tokenizer).metrics
        results = {}
        for name, arm in arms.items():
            with arm.applied(model, adapter):
                scores = bench.evaluate(model, tokenizer).metrics
            results[name] = {metric: paired_change(intact[metric], values).model_dump() for metric, values in scores.items()}
            text = ", ".join(f"{m} {r['intact']:.1f} → {r['ablated']:.1f}%" for m, r in results[name].items())
            print(f"[{bench.name}] {name}: {text}", flush=True)
        out["benchmarks"][bench.name] = results
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(out, indent=2) + "\n")
        pending.replace(path)


if __name__ == "__main__":
    main()
