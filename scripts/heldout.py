"""KL, next-token loss and kept share of every ablation arm on held-out text. GPU.

    python scripts/heldout.py --config experiments/open-start/heldout.yaml

Each corpus is scored on its own. Writes <results_dir>/<run_id>/heldout.json: corpus to arm to `metrics.ArmScore`.
"""

import sys

from ranges.ablation import configured_arms
from ranges.artifacts import write_json
from ranges.batching import text_batches
from ranges.config import HeldoutRunConfig, load_run_config
from ranges.corpus import collect_windows
from ranges.metrics import score_arms
from ranges.model import load_model


def main() -> None:
    cfg = load_run_config(HeldoutRunConfig, sys.argv[1:])
    model, tokenizer = load_model(cfg.model, cfg.device)
    arms = configured_arms(cfg, model)
    scores = {}
    for corpus, windows in collect_windows(cfg.text, tokenizer).items():
        batches = text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, model.device)
        by_arm = score_arms(model, batches, arms)
        scores[corpus] = {name: score.model_dump() for name, score in by_arm.items()}
        for name, score in by_arm.items():
            print(
                f"[heldout] {corpus} / {name}: KL {score.kl:.4f}, kept {score.kept_share:.4f}, "
                f"loss {score.loss_intact:.4f} → {score.loss_ablated:.4f}",
                flush=True,
            )
    write_json(cfg.result_dir / "heldout.json", {"config": cfg.model_dump(mode="json"), "scores": scores})


if __name__ == "__main__":
    main()
