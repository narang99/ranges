"""Build the experiment report from the saved training and evaluation records."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer", choices=("mlp", "attention"), default="mlp")
    args = parser.parse_args()
    folder, writer = HERE, "MLP"
    text_path, benchmarks_path = "qwen3-text-eval/ablation.json", "qwen3-benchmark-eval/benchmarks.json"
    learned_arm = "learned"
    if args.writer == "attention":
        folder, writer = HERE.parent / "attention-writer", "attention writer"
        text_path, benchmarks_path = "qwen3-attn-stability-eval/ablation.json", "qwen3-attn-benchmark-eval/benchmarks.json"
        learned_arm = "stable seed 0"
    training = json.loads((folder / "training.json").read_text())
    text = json.loads((folder / text_path).read_text())
    benchmarks = json.loads((folder / benchmarks_path).read_text())
    expected = {b["kind"] if b["kind"] != "arc" else f"arc_{b['subset']}" for b in benchmarks["config"]["benchmarks"]}
    if benchmarks["benchmarks"].keys() != expected:
        raise ValueError("Benchmark results are incomplete")
    text_arms = {row["name"]: row for row in text["ablations"]}
    names = ["p5/p95", "learned"]
    heldout = [text_arms["p5/p95"], text_arms[learned_arm] | {"name": "learned"}]
    if any(arms.keys() != set(names) for arms in benchmarks["benchmarks"].values()):
        raise ValueError("Benchmark and text results scored different ablation arms")

    lines = [
        f"# Qwen3-8B {writer} learned thresholds",
        "",
        f"Fit the {writer} in {len(training['layers'])} layers in {len(training['steps']):,} Adam steps.",
        f"The training loss used {sum(step['positions'] for step in training['steps']):,} next-token positions.",
        "",
        "## Held-out next-token predictions",
        "",
        f"WikiText-2 validation, {heldout[0]['positions']:,} scored positions. Loss and KL are in nats per position.",
        "",
        "| Model | Active share | Next-token loss | Δ loss | KL from intact |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Intact | 100% | {heldout[0]['loss_intact']:.4f} | 0 | 0 |",
    ]
    for row in heldout:
        lines.append(
            f"| {row['name']} | {row['active_share']:.2%} | {row['loss_ablated']:.4f} | "
            f"{row['loss_change']:+.4f} | {row['kl_per_position']:.4f} |"
        )

    lines += [
        "",
        "## Benchmarks",
        "",
        "Accuracy is shown for the same seeded sample in each arm. Parentheses show change from intact in percentage points.",
        "",
        "| Benchmark | Metric | Items | Intact | " + " | ".join(names) + " |",
        "| --- | --- | ---: | ---: |" + " ---: |" * len(names),
    ]
    for benchmark, arms in benchmarks["benchmarks"].items():
        for metric, intact in arms[names[0]].items():
            scores = [arms[name][metric] for name in names]
            cells = [f"{r['ablated']:.1f}% ({r['change']:+.1f})" for r in scores]
            lines.append(f"| {benchmark} | {metric} | {intact['n']} | {intact['intact']:.1f}% | " + " | ".join(cells) + " |")

    lines += [
        "",
        "MMLU, ARC, HellaSwag, and WinoGrande use zero-shot continuation likelihood. GSM8K uses five-shot greedy",
        "generation with up to 256 new tokens. The strict metric requires a `####` answer marker.",
        "The flexible metric scores the last number in the reply. The benchmark JSON includes paired standard errors.",
        "",
        f"The learned-band figures use batch-order seed {training['config']['seed']}. Active share covers the last eight layers.",
        "",
        f"[Training trace](training.json) · [Held-out metrics]({text_path}) · [Benchmark metrics]({benchmarks_path})",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
