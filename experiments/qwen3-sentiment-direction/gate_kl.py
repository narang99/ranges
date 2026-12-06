"""Held-out KL of one trained gate, for the sweep. GPU.

    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-w0.25-seed0

- Gates every layer with `runs/<run>/thresholds.safetensors` (MLP) and, if present, `attention_thresholds.safetensors`.
- Corpora as `heldout_kl.py`: WikiText-2 validation (24k tokens) and IMDB test reviews (10k tokens).
- `kept share`: the kept fraction of all gated cells (3,072 MLP and 2,048 attention units per layer and token).
- Writes `runs/<run>/heldout.json`.
"""

import argparse
import json
from pathlib import Path

from gates import JointAblation, WriterGate
from heldout_kl import evaluate
from ranges.config import BandArm, Qwen3Model
from ranges.models import adapter_for

UNITS = {"mlp": 3072, "attention": 2048}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    folder = Path("runs") / args.run
    attention = folder / "attention_thresholds.safetensors"
    gate = WriterGate(
        name=args.run,
        mlp=BandArm(name="mlp", thresholds=folder / "thresholds.safetensors"),
        attention=BandArm(name="attention", thresholds=attention) if attention.exists() else None,
    )
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    arm = JointAblation(gate, list(range(model.config.num_hidden_layers)), model.device)
    results = evaluate(model, adapter, tokenizer, [arm])
    out = {}
    for corpus, by_arm in results.items():
        r = by_arm[args.run]
        units = {w: UNITS[w] for w in r["replaced_share"]}
        kept = sum((1 - r["replaced_share"][w]) * n for w, n in units.items()) / sum(units.values())
        out[corpus] = {"kl": r["kl_per_position"], "loss_change": r["loss_change"], "kept_share": kept,
                       "kept_share_per_writer": {w: 1 - v for w, v in r["replaced_share"].items()}}
    (folder / "heldout.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[heldout] {args.run}: {json.dumps(out)}")


if __name__ == "__main__":
    main()
