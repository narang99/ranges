"""Capability benchmarks of the intact model and every ablation arm, on the same items. GPU.

    python scripts/benchmarks.py --config experiments/open-start/benchmarks.yaml

Runs model-written code (HumanEval): use a throwaway machine. Writes to <results_dir>/<run_id>/, after each benchmark:
- `benchmarks.json`: benchmark to arm to metric, with the change from intact and its paired standard error;
- `<benchmark>_items.json`: per arm the score of every item, and every generated reply.
"""

import sys

from ranges.ablation import configured_arms
from ranges.artifacts import write_json
from ranges.benchmarks import benchmark_for
from ranges.benchmarks.comparison import compare_arms
from ranges.config import BenchmarkRunConfig, load_run_config
from ranges.model import load_model


def main() -> None:
    cfg = load_run_config(BenchmarkRunConfig, sys.argv[1:])
    model, tokenizer = load_model(cfg.model, cfg.device)
    arms = configured_arms(cfg, model)
    results = {}
    for benchmark in map(benchmark_for, cfg.benchmarks):
        items, changes = compare_arms(benchmark, model, tokenizer, arms)
        results[benchmark.name] = {
            arm: {metric: change.model_dump() for metric, change in by_metric.items()} for arm, by_metric in changes.items()
        }
        by_arm = {arm: scores.model_dump() for arm, scores in items.items()}
        write_json(cfg.result_dir / f"{benchmark.name}_items.json", by_arm)
        write_json(cfg.result_dir / "benchmarks.json", {"config": cfg.model_dump(mode="json"), "benchmarks": results})


if __name__ == "__main__":
    main()
