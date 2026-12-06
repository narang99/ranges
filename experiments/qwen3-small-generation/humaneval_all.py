"""Run a base Qwen3 on every HumanEval problem (greedy completion) and save each output with pass/fail.

    uv run python experiments/qwen3-small-generation/humaneval_all.py --out runs/humaneval/qwen3-0.6b-base.jsonl

- Same setup as `humaneval.py` without --chat: the model completes the body after the signature and docstring.
- One JSON line per problem: task_id, entry_point, prompt, completion, passed, error.
- pass@1 with greedy decoding on the original HumanEval tests (not the extra EvalPlus tests).
"""

import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset
from humaneval import BASE_STOPS, passes

from ranges.generation import generate, load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    tasks = load_dataset("openai/openai_humaneval", split="test")
    model, tokenizer = load_model(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed, start = 0, time.time()
    with args.out.open("w") as f:
        for i, task in enumerate(tasks):
            out = generate(model, tokenizer, task["prompt"], max_new_tokens=args.max_new_tokens, stop=BASE_STOPS)
            ok, error = passes(f"{task['prompt']}{out.completion}\n\n{task['test']}\ncheck({task['entry_point']})\n")
            passed += ok
            row = dict(task_id=task["task_id"], entry_point=task["entry_point"], prompt=task["prompt"],
                       completion=out.completion, passed=ok, error=error, new_tokens=out.new_tokens)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {task['task_id']} {'PASS' if ok else 'FAIL'}  running pass@1 {passed / (i + 1):.3f}  {time.time() - start:.0f}s", flush=True)
    print(f"[done] {args.model}: pass@1 {passed}/{len(tasks)} = {passed / len(tasks):.3f}")


if __name__ == "__main__":
    main()
