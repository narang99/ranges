"""Collect the sweep: one row per run with its settings, training KL and held-out KL. CPU.

    python experiments/qwen3-sentiment-direction/sweep_table.py run_id [run_id ...]

Reads `runs/<run>/training.json` and `runs/<run>/heldout.json` (`gate_kl.py`); writes `sweep.md`.
"""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent


def row(run: str) -> str:
    training = json.loads((Path("runs") / run / "training.json").read_text())
    heldout = json.loads((Path("runs") / run / "heldout.json").read_text())
    config, t = training["config"], training["training"]
    writers = "MLP + attention" if config.get("attention_thresholds") else "MLP"
    steps = training["steps"]
    last = steps[-max(1, len(steps) // t["epochs"]):]
    wiki, imdb = heldout["wikitext validation"], heldout["imdb test"]
    return (f"| `{run}` | {writers} | {training['start_band'][0]}/{training['start_band'][1]} | {t['sparsity_weight']} | "
            f"{t['pairs']} | {t['lr']} {t['schedule']} x{t['epochs']} | {config['seed']} | "
            f"{statistics.mean(s['kl'] for s in last):.3f} | {wiki['kl']:.3f} | {imdb['kl']:.3f} | "
            f"{wiki['loss_change']:+.3f} | {wiki['kept_share']:.3f} | {training['seconds'] / 60:.0f} |")


def main() -> None:
    lines = ["# Sweep: learned gates for Qwen3-0.6B-Base, every layer", "",
             "Held-out KL per position against the intact model. Kept share: kept fraction of all gated cells on WikiText "
             "validation. Training KL: mean over the last epoch.", "",
             "| run | writers | start | sparsity | pairs | lr, schedule, epochs | seed | train KL | WikiText KL | IMDB KL | "
             "WikiText loss change | kept share | minutes |",
             "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [row(run) for run in sys.argv[1:]]
    (HERE / "sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
