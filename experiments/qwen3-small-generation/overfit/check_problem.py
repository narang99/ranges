"""Generate one HumanEval problem intact and under each band arm, and run its tests. GPU.

    python experiments/qwen3-small-generation/overfit/check_problem.py --task HumanEval/2 \
        --arm "p5/p95=runs/qwen3-0.6b-poles/thresholds.safetensors:p5:p95:p50" \
        --arm "overfit-2=runs/qwen3-0.6b-two-tail-overfit-humaneval2/thresholds.safetensors:lo:hi:replacement"

- An arm is `name=thresholds file:low key:high key:replacement key`, gating every layer.
- Prints each reply and PASS or FAIL, and writes `check_<task>.json` next to this script.
"""

import argparse
import json
from pathlib import Path

import torch

from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import STOP_STRINGS, load_problems, passes, program
from ranges.config import Qwen3Model
from ranges.generation import generate
from ranges.models import adapter_for


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="HumanEval/2")
    parser.add_argument("--problems", type=Path, default=Path("experiments/qwen3-small-generation/humaneval_first92.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--arm", action="append", default=[])
    args = parser.parse_args()

    problem = next(p for p in load_problems(args.problems) if p["task_id"] == args.task)
    adapter = adapter_for(Qwen3Model(name=args.model, dtype=args.dtype))
    model, tokenizer = adapter.load("cuda" if torch.cuda.is_available() else "cpu")
    layers = list(range(model.config.num_hidden_layers))
    results = {}

    def run(name: str) -> None:
        out = generate(model, tokenizer, problem["prompt"], max_new_tokens=256, stop=STOP_STRINGS)
        ok = passes(program(problem, out.completion), 10.0)
        results[name] = {"completion": out.completion, "passed": ok}
        print(f"=== {name}: {'PASS' if ok else 'FAIL'} ===\n{out.completion.rstrip()}\n")

    run("intact")
    for spec in args.arm:
        name, rest = spec.split("=", 1)
        path, low, high, replacement = rest.split(":")
        with MeanAblation(load_poles(Path(path), low, high, model.device, replacement), layers).applied(model, adapter):
            run(name)
    out_path = Path(__file__).parent / f"check_{args.task.replace('/', '-')}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
