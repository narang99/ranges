"""Compare threshold agreement across batch-order seeds on the same starting bands."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import torch
from safetensors.torch import load_file

from ranges.learned_bands import MIN_WIDTH

HERE = Path(__file__).resolve().parent
UNSTABLE = 0.1
RUNS = {
    "baseline": ["qwen3-trained", "qwen3-baseline-seed1", "qwen3-baseline-seed2"],
    "stable": [f"qwen3-stable-seed{seed}" for seed in range(3)],
}


def offsets(runs: list[Path]) -> tuple[torch.Tensor, list[int]]:
    """Stack offsets as [seed, bound, layer, neuron] in units of the initial band width."""
    records = [load_file(run / "thresholds.safetensors") for run in runs]
    first = records[0]
    anchors = ("layers", "start_lo", "start_hi", "replacement")
    for run, record in zip(runs, records, strict=True):
        if any(not torch.equal(record[key], first[key]) for key in anchors):
            raise ValueError(f"{run} has different starting bands or layers")
    width = (first["start_hi"] - first["start_lo"]).clamp_min(MIN_WIDTH)
    stack = torch.stack([torch.stack([(r[key] - first[f"start_{key}"]) / width for key in ("lo", "hi")]) for r in records])
    if not torch.isfinite(stack).all():
        raise ValueError("The threshold offsets contain non-finite values")
    return stack, first["layers"].tolist()


def threshold_agreement(stack: torch.Tensor, layers: list[int]) -> dict:
    """Measure spread per threshold and correlation per layer and bound."""
    spread = stack.std(dim=0)
    unstable = spread.amax(dim=0) > UNSTABLE
    centered = stack.double() - stack.double().mean(dim=-1, keepdim=True)
    unit = torch.nn.functional.normalize(centered, dim=-1)
    pairs = {(a, b): (unit[a] * unit[b]).sum(dim=-1) for a, b in combinations(range(len(stack)), 2)}
    correlations = torch.stack(list(pairs.values())).mean(dim=0)
    return {
        "median_offset_std": float(spread.median()),
        "median_absolute_mean_offset": float(stack.mean(dim=0).abs().median()),
        "mean_pairwise_pearson": float(correlations.mean()),
        "pearson_by_seed_pair": {f"{a}-{b}": float(corr.mean()) for (a, b), corr in pairs.items()},
        "unstable_neuron_count": int(unstable.sum()),
        "unstable_neuron_share": float(unstable.float().mean()),
        "layers": [
            {
                "layer": layer,
                "lower_median_offset_std": float(spread[0, row].median()),
                "upper_median_offset_std": float(spread[1, row].median()),
                "lower_pearson": float(correlations[0, row]),
                "upper_pearson": float(correlations[1, row]),
                "unstable_neuron_share": float(unstable[row].float().mean()),
            }
            for row, layer in enumerate(layers)
        ],
    }


def compare(group: str, run_names: list[str], eval_rows: dict[str, dict]) -> dict:
    runs = [Path("runs") / name for name in run_names]
    training = [json.loads((path / "training.json").read_text()) for path in runs]
    steps = [len(record["steps"]) for record in training]
    settings = training[0]["training"]
    if any(record["training"] != settings for record in training) or len(set(steps)) != 1:
        raise ValueError(f"The {group} runs have inconsistent training settings or step counts")
    if [record["config"]["seed"] for record in training] != [0, 1, 2]:
        raise ValueError(f"Expected batch-order seeds 0, 1, and 2 in the {group} group")
    stack, layers = offsets(runs)
    fields = ("active_share", "kl_per_position", "loss_change")
    heldout = [{field: eval_rows[f"{group} seed {seed}"][field] for field in fields} for seed in range(len(runs))]
    values_by_field = {field: [row[field] for row in heldout] for field in fields}
    return {
        "learning_rate": settings["lr"],
        "schedule": settings["schedule"],
        "epochs": settings["epochs"],
        "steps_per_seed": steps[0],
        "thresholds": threshold_agreement(stack, layers),
        "heldout_by_seed": heldout,
        "heldout_summary": {
            field: {
                "mean": mean(values),
                "std": stdev(values),
                "min": min(values),
                "max": max(values),
            }
            for field, values in values_by_field.items()
        },
    }


def report(data: dict, writer: str, eval_path: str) -> str:
    lines = [
        f"# Qwen3-8B {writer} threshold stability across seeds",
        "",
        "Both settings use the same Qwen3 checkpoint, WikiText windows, starting bands, and layers 28–35.",
        "Seeds 0, 1, and 2 change the initial batch order. Each run repeats that order across epochs.",
        "",
        "| Adam learning rate | Epochs | Steps per seed | Offset Pearson ↑ | Median offset SD ↓ | Median absolute move | Unstable channels ↓ |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in data.values():
        t = run["thresholds"]
        lines.append(
            f"| {run['learning_rate']} | {run['epochs']} | {run['steps_per_seed']:,} | {t['mean_pairwise_pearson']:.3f} "
            f"| {t['median_offset_std']:.4f} | {t['median_absolute_mean_offset']:.4f} "
            f"| {t['unstable_neuron_count']:,} ({t['unstable_neuron_share']:.3%}) |"
        )
    lines += [
        "",
        "Offsets are measured in units of each channel's starting p5–p95 width.",
        "Pearson correlation is averaged over seed pairs, layers, and bounds.",
        "Median absolute move is the median magnitude of each threshold's mean offset across the three seeds.",
        "A writer channel is unstable if either threshold's sample standard deviation exceeds 0.1 starting widths.",
        "",
        "## Held-out WikiText-2",
        "",
        "| Adam learning rate | Seed | Active share | KL from intact | Δ next-token loss |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in data.values():
        for seed, row in enumerate(run["heldout_by_seed"]):
            lines.append(
                f"| {run['learning_rate']} | {seed} | {row['active_share']:.2%} "
                f"| {row['kl_per_position']:.5f} | {row['loss_change']:+.5f} |"
            )
    lines += [
        "",
        "KL and loss changes are in nats per scored position. Both schedules are constant.",
        "The study varies batch order while holding the training text fixed.",
        "",
        f"[Per-layer and per-pair statistics](stability.json) · [Held-out evaluation]({eval_path})",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer", choices=("mlp", "attention"), default="mlp")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder, prefix, writer = HERE, "qwen3", "MLP"
    runs = RUNS
    if args.writer == "attention":
        folder, prefix, writer = HERE.parent / "attention-writer", "qwen3-attn", "attention writer"
        runs = {group: [f"{prefix}-{group}-seed{seed}" for seed in range(3)] for group in RUNS}
    eval_path = f"{prefix}-stability-eval/ablation.json"
    evaluated = json.loads((folder / eval_path).read_text())
    rows = {row["name"]: row for row in evaluated["ablations"]}
    results = {group: compare(group, run_names, rows) for group, run_names in runs.items()}
    (folder / "stability.json").write_text(json.dumps(results, indent=2) + "\n")
    (folder / "stability.md").write_text(report(results, writer, eval_path))


if __name__ == "__main__":
    main()
