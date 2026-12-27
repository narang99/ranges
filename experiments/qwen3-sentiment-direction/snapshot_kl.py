"""Held-out KL of every saved snapshot of an MLP run: its path of KL against kept share. GPU.

    python experiments/qwen3-sentiment-direction/snapshot_kl.py --run qwen3-0.6b-mlp-open-w4-seed0
    python experiments/qwen3-sentiment-direction/snapshot_kl.py --run qwen3-8b-mlp-open-w4-seed0 --model Qwen/Qwen3-8B-Base --revision <sha> --mix

- Reads `runs/<run>/thresholds_epoch<N>.safetensors` (`training.snapshot_epochs`). Corpora as `heldout_kl.py`.
- Writes `runs/<run>/snapshot_heldout.json`: corpus -> epoch -> KL, loss change and kept share.
"""

import argparse
import json
import re
from pathlib import Path

from gates import JointAblation, WriterGate
from heldout_kl import CORPORA, MIX_CORPORA, evaluate
from ranges.config import BandArm, Qwen3Model
from ranges.models import adapter_for


def snapshots_by_epoch(folder: Path) -> dict[int, Path]:
    paths = folder.glob("thresholds_epoch*.safetensors")
    return dict(sorted((int(re.search(r"epoch(\d+)", path.name)[1]), path) for path in paths))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--mix", action="store_true", help="The held-out sets of the 8B mix run instead of WikiText + IMDB.")
    args = parser.parse_args()
    folder = Path("runs") / args.run
    snapshots = snapshots_by_epoch(folder)
    if not snapshots:
        raise FileNotFoundError(f"No thresholds_epoch*.safetensors in {folder}")
    adapter = adapter_for(Qwen3Model(name=args.model, revision=args.revision, dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    layers = list(range(model.config.num_hidden_layers))
    arms = [
        JointAblation(WriterGate(name=str(epoch), mlp=BandArm(name="mlp", thresholds=path)), layers, model.device)
        for epoch, path in snapshots.items()
    ]
    out = {
        corpus: {
            epoch: {
                "kl": r["kl_per_position"],
                "loss_change": r["loss_change"],
                "kept_share": 1 - r["replaced_share"]["mlp"],
            }
            for epoch, r in by_epoch.items()
        }
        for corpus, by_epoch in evaluate(model, adapter, tokenizer, arms, MIX_CORPORA if args.mix else CORPORA).items()
    }
    (folder / "snapshot_heldout.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[snapshots] {json.dumps(out)}")


if __name__ == "__main__":
    main()
