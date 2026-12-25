"""Collect the sweep: one row per run with its settings, training KL and held-out KL. CPU.

    python experiments/qwen3-sentiment-direction/sweep_table.py run_id [run_id ...] [--out seeds.md]

Reads `runs/<run>/training.json` and `runs/<run>/heldout.json` (`gate_kl.py`); writes `sweep.md`.
The table is rebuilt from the runs named, so it holds only those. When older runs are not on this machine, pass
`--out` and paste the new rows into `sweep.md` by hand.
Runs named `*-fixed-pLOpHI` are unlearned start bands (`gate_kl.py --thresholds`, no training.json).
They go in a separate baseline table.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).parent


def gated_layers(heldout: dict) -> str:
    """The layers the score gates. Runs scored before `gate_kl.py --layer-start` gate all 28."""
    first, last = heldout["wikitext validation"].get("gated_layers", [0, 27])
    return f"{first}-{last}"


def start_of(training: dict) -> str:
    if training["training"].get("start_open"):
        return "open (all kept)"
    return "/".join(training["start_band"])


def row(run: str) -> str:
    training = json.loads((Path("runs") / run / "training.json").read_text())
    heldout = json.loads((Path("runs") / run / "heldout.json").read_text())
    config, t = training["config"], training["training"]
    writers = "MLP + attention" if config.get("attention_thresholds") else "MLP"
    steps = training["steps"]
    last = steps[-max(1, len(steps) // t["epochs"]):]
    wiki, imdb = heldout["wikitext validation"], heldout["imdb test"]
    return (f"| `{run}` | {writers} | {gated_layers(heldout)} | {start_of(training)} | {t['sparsity_weight']} | "
            f"{t['pairs']} | {t['lr']} {t['schedule']} x{t['epochs']} | {config['seed']} | "
            f"{statistics.mean(s['kl'] for s in last):.3f} | {wiki['kl']:.3f} | {imdb['kl']:.3f} | "
            f"{wiki['loss_change']:+.3f} | {wiki['kept_share']:.3f} | {training['seconds'] / 60:.0f} |")


def fixed_row(run: str) -> str:
    """A fixed start band: the baseline a learned gate starting there should beat."""
    heldout = json.loads((Path("runs") / run / "heldout.json").read_text())
    wiki, imdb = heldout["wikitext validation"], heldout["imdb test"]
    writers = " + ".join("MLP" if w == "mlp" else w for w in wiki["kept_share_per_writer"])
    match = re.search(r"fixed-(p[\d.]+)(p[\d.]+)$", run)
    band = f"{match[1]}/{match[2]}" if match else "random: lo from p5-p20, hi from p80-p95"
    return (f"| `{run}` | {writers} | {gated_layers(heldout)} | {band} | {wiki['kl']:.3f} | {imdb['kl']:.3f} | "
            f"{wiki['loss_change']:+.3f} | {wiki['kept_share']:.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="sweep.md", help="File name inside the experiment folder.")
    args = parser.parse_args()
    learned = [run for run in args.runs if "-fixed-" not in run]
    fixed = [run for run in args.runs if "-fixed-" in run]
    lines = ["# Sweep: learned gates for Qwen3-0.6B-Base", "",
             "Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText "
             "validation. Training KL: mean over the last epoch.", "",
             "| run | writers | layers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | "
             "WikiText loss change | kept share | minutes |",
             "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [row(run) for run in learned]
    if fixed:
        lines += ["", "## Fixed start bands (no learning)", "",
                  "| run | writers | layers | band | WikiText KL | IMDB KL | WikiText loss change | kept share |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
        lines += [fixed_row(run) for run in fixed]
    (HERE / args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
