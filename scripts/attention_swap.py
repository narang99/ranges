"""Generation benchmarks with borrowed attention patterns. GPU.

    python scripts/attention_swap.py --config experiments/attention-swap/attention_swap.yaml

See `ranges.attention_swap`. Writes to <results_dir>/<run_id>/, after each benchmark:
- `benchmarks.json`: benchmark to arm to metric, with the change from intact. The swap arm is named
  `<running> with <donor> patterns`.
- `<benchmark>_items.json`: per arm the score of every item, and every reply.
"""

import json
import sys

from ranges.ablation import configured_arms
from ranges.artifacts import write_json
from ranges.attention_swap import swapped_scores
from ranges.benchmarks import benchmark_for
from ranges.benchmarks.base import GenerationBenchmark
from ranges.benchmarks.comparison import compare_arms
from ranges.benchmarks.stats import paired_change
from ranges.config import AttentionSwapRunConfig, load_run_config
from ranges.model import load_model


def main() -> None:
    cfg = load_run_config(AttentionSwapRunConfig, sys.argv[1:])
    benchmarks = [benchmark_for(spec) for spec in cfg.benchmarks]
    if not_generation := [b.name for b in benchmarks if not isinstance(b, GenerationBenchmark)]:
        raise ValueError(f"Pattern swaps need generation benchmarks, not {not_generation}")
    model, tokenizer = load_model(cfg.model, cfg.device)
    model.set_attn_implementation("eager")
    arms = configured_arms(cfg, model)
    running, donor = arms[cfg.running], arms[cfg.donor] if cfg.donor is not None else None
    swap_name = f"{cfg.running} with {cfg.donor or 'intact'} patterns"
    summary_path = cfg.result_dir / "benchmarks.json"
    results = json.loads(summary_path.read_text())["benchmarks"] if summary_path.exists() else {}
    for benchmark in benchmarks:
        items, changes = compare_arms(benchmark, model, tokenizer, {cfg.running: running})
        items[swap_name] = swapped_scores(model, tokenizer, benchmark, donor, running)
        changes[swap_name] = {
            metric: paired_change(items["intact"].metrics[metric], correct)
            for metric, correct in items[swap_name].metrics.items()
        }
        for metric, change in changes[swap_name].items():
            print(f"[{benchmark.name}] {swap_name}: {metric} {change.intact:.1f} → {change.ablated:.1f}%", flush=True)
        results[benchmark.name] = {
            arm: {metric: change.model_dump() for metric, change in by_metric.items()} for arm, by_metric in changes.items()
        }
        write_json(cfg.result_dir / f"{benchmark.name}_items.json", {arm: scores.model_dump() for arm, scores in items.items()})
        write_json(summary_path, {"config": cfg.model_dump(mode="json"), "benchmarks": results})


if __name__ == "__main__":
    main()
