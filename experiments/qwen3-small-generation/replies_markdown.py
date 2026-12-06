"""Write a Markdown page of HumanEval problems with the intact and the ablated model's replies side by side. No GPU.

    uv run python experiments/qwen3-small-generation/replies_markdown.py \
        --run experiments/qwen3-small-generation/qwen3-0.6b-humaneval --arm p5/p95 --broken 10 --kept 10

- Broken: pass intact, fail ablated. `--broken` of them, spread evenly over the problem order.
- Kept: pass under both. Up to `--kept` of them, in problem order.
- Each problem is a section: the prompt, then each reply as the model wrote it (the body after the prompt).
"""

import argparse
import json
from pathlib import Path


def spread(indices: list[int], count: int) -> list[int]:
    if len(indices) <= count:
        return indices
    step = len(indices) / count
    return [indices[int(k * step)] for k in range(count)]


def section(problem: dict, intact: str, ablated: str, arm: str, outcome: str) -> str:
    return "\n".join([
        f"## {problem['task_id']}: `{problem['entry_point']}` ({outcome})",
        "",
        "**Prompt**",
        "",
        "```python",
        problem["prompt"].strip("\n"),
        "```",
        "",
        "**Intact reply**",
        "",
        "```python",
        intact.rstrip() or "# (empty)",
        "```",
        "",
        f"**Ablated reply ({arm})**",
        "",
        "```python",
        ablated.rstrip() or "# (empty)",
        "```",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--problems", type=Path, default=Path("experiments/qwen3-small-generation/humaneval_first92.jsonl"))
    parser.add_argument("--arm", default="p5/p95")
    parser.add_argument("--broken", type=int, default=10)
    parser.add_argument("--kept", type=int, default=10)
    args = parser.parse_args()

    problems = [json.loads(line) for line in args.problems.read_text().splitlines() if line.strip()]
    items = json.loads((args.run / "humaneval_items.json").read_text())
    intact_pass, ablated_pass = items["intact"]["metrics"]["pass"], items[args.arm]["metrics"]["pass"]
    intact_text, ablated_text = items["intact"]["samples"], items[args.arm]["samples"]
    broken = spread([i for i, (a, b) in enumerate(zip(intact_pass, ablated_pass)) if a and not b], args.broken)
    kept = [i for i, (a, b) in enumerate(zip(intact_pass, ablated_pass)) if a and b][: args.kept]

    n = len(problems)
    lines = [
        f"# HumanEval replies: intact vs {args.arm} ablation, Qwen3-0.6B-Base",
        "",
        f"- Problems: the first {n} of HumanEval, greedy completion of the function body.",
        f"- Intact passes {sum(intact_pass)}/{n}; {args.arm} passes {sum(ablated_pass)}/{n}.",
        f"  - Broken (intact pass, ablated fail): {sum(a and not b for a, b in zip(intact_pass, ablated_pass))}.",
        f"  - Kept (pass under both): {sum(a and b for a, b in zip(intact_pass, ablated_pass))}.",
        f"  - Gained (ablated pass only): {sum(b and not a for a, b in zip(intact_pass, ablated_pass))}.",
        f"- Below: {len(broken)} broken problems, spread over the set, then {len(kept)} kept ones.",
        "",
        "# Broken by the ablation",
        "",
    ]
    lines += [section(problems[i], intact_text[i], ablated_text[i], args.arm, "intact pass, ablated fail") for i in broken]
    lines += ["# Still passing under the ablation", ""]
    lines += [section(problems[i], intact_text[i], ablated_text[i], args.arm, "pass under both") for i in kept]
    out = args.run / f"replies_{args.arm.replace('/', '-')}.md"
    out.write_text("\n".join(lines))
    print(f"[saved] {out}: {len(broken)} broken, {len(kept)} kept")


if __name__ == "__main__":
    main()
