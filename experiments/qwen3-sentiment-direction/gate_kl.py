"""Held-out KL of one trained gate, for the sweep. GPU.

    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-w0.25-seed0

- Gates every layer from `--layer-start` (default 0) with `runs/<run>/thresholds.safetensors` (MLP) and, if present,
  `attention_thresholds.safetensors`.
- Corpora as `heldout_kl.py`: WikiText-2 validation (24k tokens) and IMDB test reviews (10k tokens).
- `kept share`: the kept fraction of all gated cells (3,072 MLP and 2,048 attention units per layer and token).
  `kept_share_all_layers` also counts the cells of the ungated layers, all kept, to compare with all-layer gates.
- `--gate RUN` scores another run's learned gate, e.g. an all-layer gate applied only from `--layer-start`.
- Writes `runs/<run>/heldout.json`.
- A fixed (unlearned) band, as the baseline for a learned one: pass `--thresholds`, `--low`, `--high`
  (and `--attention-thresholds` for both writers). `--run` then only names the output folder.

    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-fixed-p10p90 \
        --thresholds runs/qwen3-0.6b-start-bands/mlp.safetensors --low p10 --high p90
"""

import argparse
import json
from pathlib import Path

from gates import JointAblation, WriterGate
from heldout_kl import evaluate
from ranges.config import BandArm, Qwen3Model
from ranges.models import adapter_for

UNITS = {"mlp": 3072, "attention": 2048}


def gate_for(folder: Path, args: argparse.Namespace) -> WriterGate:
    """The run's learned gate, or the fixed band named on the command line."""
    if args.thresholds is not None:
        attention = args.attention_thresholds
        return WriterGate(
            name=folder.name,
            mlp=BandArm(name="mlp", thresholds=args.thresholds, low=args.low, high=args.high,
                       replacement="p50"),
            attention=BandArm(name="attention", thresholds=attention, low=args.low, high=args.high,
                             replacement="p50")
            if attention is not None else None,
        )
    learned = Path("runs") / args.gate if args.gate is not None else folder
    attention = learned / "attention_thresholds.safetensors"
    return WriterGate(
        name=folder.name,
        mlp=BandArm(name="mlp", thresholds=learned / "thresholds.safetensors"),
        attention=BandArm(name="attention", thresholds=attention) if attention.exists() else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--thresholds", type=Path, help="Fixed MLP band instead of the run's learned one.")
    parser.add_argument("--attention-thresholds", type=Path)
    parser.add_argument("--gate", help="Run whose learned gate to score. Default: --run.")
    parser.add_argument("--layer-start", type=int, default=0, help="First gated layer; earlier layers stay intact.")
    parser.add_argument("--low", default="lo")
    parser.add_argument("--high", default="hi")
    args = parser.parse_args()
    folder = Path("runs") / args.run
    folder.mkdir(parents=True, exist_ok=True)
    gate = gate_for(folder, args)
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    n_layers = model.config.num_hidden_layers
    gated_layers = list(range(args.layer_start, n_layers))
    arm = JointAblation(gate, gated_layers, model.device)
    results = evaluate(model, adapter, tokenizer, [arm])
    out = {}
    for corpus, by_arm in results.items():
        r = by_arm[args.run]
        units = {w: UNITS[w] for w in r["replaced_share"]}
        kept = sum((1 - r["replaced_share"][w]) * n for w, n in units.items()) / sum(units.values())
        out[corpus] = {"kl": r["kl_per_position"], "loss_change": r["loss_change"], "kept_share": kept,
                       "kept_share_all_layers": 1 - (1 - kept) * len(gated_layers) / n_layers,
                       "gated_layers": [gated_layers[0], gated_layers[-1]],
                       "kept_share_per_writer": {w: 1 - v for w, v in r["replaced_share"].items()}}
    (folder / "heldout.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[heldout] {args.run}: {json.dumps(out)}")


if __name__ == "__main__":
    main()
