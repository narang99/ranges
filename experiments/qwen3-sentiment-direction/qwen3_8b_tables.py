"""Markdown tables for the Qwen3-8B README, next to the 0.6B numbers. CPU, reads saved JSON only.

    python experiments/qwen3-sentiment-direction/qwen3_8b_tables.py

- Held out: `qwen3-8b-heldout-{wikitext,python,math}/ablation.json` (scripts/ablation.py), with the 0.6B
  `qwen3-0.6b-heldout-{wikitext,python}/ablation.json` alongside (0.6B has no math held-out set).
- Benchmarks: `qwen3-8b-benchmarks/benchmarks.json`, with `qwen3-0.6b-open-benchmarks/benchmarks.json`.
- Edges: `qwen3-8b-mlp-open-w4-seed0/edge_summary.json` (threshold_histograms.py).
- Training: `qwen3-8b-mlp-open-w4-seed0/training.json` (seconds, peak memory, batches).
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
ARMS = {"p5/p95": "fixed p5/p95", "open two-threshold": "learned gate"}
BENCHMARKS = [
    ("arc_challenge", "acc", "ARC-Challenge"),
    ("arc_easy", "acc", "ARC-Easy"),
    ("winogrande", "acc", "WinoGrande"),
    ("hellaswag", "acc", "HellaSwag"),
    ("mmlu", "acc", "MMLU"),
    ("gsm8k", "strict", "GSM8K strict"),
    ("humaneval", "pass", "HumanEval pass@1"),
]


def ablations(folder: str) -> dict[str, dict] | None:
    path = HERE / folder / "ablation.json"
    return {a["name"]: a for a in json.loads(path.read_text())["ablations"]} if path.exists() else None


def heldout_tables() -> list[str]:
    lines = []
    for domain, small in [("wikitext", "qwen3-0.6b-heldout-wikitext"), ("python", "qwen3-0.6b-heldout-python"), ("math", None)]:
        big = ablations(f"qwen3-8b-heldout-{domain}")
        if big is None:
            continue
        ref = ablations(small) if small else None
        first = next(iter(big.values()))
        lines += [
            f"**{domain}** (8B: {first['positions']} positions, intact loss {first['loss_intact']:.3f})",
            "",
            "| arm | 8B kept | 8B KL | 8B loss change | 0.6B kept | 0.6B KL | 0.6B loss change |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            "| intact | 100% | 0 | 0 | 100% | 0 | 0 |",
        ]
        for name, label in ARMS.items():
            a = big[name]
            row = f"| {label} | {100 * a['active_share']:.1f}% | {a['kl_per_position']:.3f} | {a['loss_change']:+.3f} |"
            if ref and name in ref:
                r = ref[name]
                row += f" {100 * r['active_share']:.1f}% | {r['kl_per_position']:.3f} | {r['loss_change']:+.3f} |"
            else:
                row += " | | |"
            lines.append(row)
        lines.append("")
    return lines


def benchmark_table() -> list[str]:
    path = HERE / "qwen3-8b-benchmarks" / "benchmarks.json"
    if not path.exists():
        return []
    big = json.loads(path.read_text())["benchmarks"]
    small = json.loads((HERE / "qwen3-0.6b-open-benchmarks" / "benchmarks.json").read_text())["benchmarks"]
    lines = [
        "| benchmark | 8B intact | 8B p5/p95 | 8B learned | 0.6B intact | 0.6B p5/p95 | 0.6B learned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, metric, label in BENCHMARKS:
        cells = []
        for results in (big, small):
            if key not in results:
                cells += ["", "", ""]
                continue
            arms = results[key]
            cells.append(f"{arms['p5/p95'][metric]['intact']:.1f}")
            cells += [f"{arms[name][metric]['ablated']:.1f}" for name in ARMS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def edge_table() -> list[str]:
    path = HERE / "qwen3-8b-mlp-open-w4-seed0" / "edge_summary.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text())["rows"]
    lines = ["| layer | median low edge pct | median high edge pct | mean replaced band (pct points) |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {r['layer']} | {r['median_low_pct']} | {r['median_high_pct']} | {r['mean_replaced_pct']} |" for r in rows]
    return lines + [""]


def training_line() -> list[str]:
    path = HERE / "qwen3-8b-mlp-open-w4-seed0" / "training.json"
    if not path.exists():
        return []
    t = json.loads(path.read_text())
    last = t["steps"][-1]
    return [
        f"Training: {len(t['steps'])} batches, {t['seconds'] / 3600:.2f} h, peak {t['peak_memory_gb']:.1f} GB; "
        f"last batch KL {last['kl']:.3f}, kept {100 * last['active_share']:.1f}%.",
        "",
    ]


def main() -> None:
    print("\n".join(training_line() + heldout_tables() + benchmark_table() + edge_table()))


if __name__ == "__main__":
    main()
