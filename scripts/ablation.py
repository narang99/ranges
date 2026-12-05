"""Score hard band ablations against intact next-token predictions on held-out text."""

import json
import sys

from ranges.ablation import ablation_result, compare, configured_ablations, text_batches
from ranges.config import AblationRunConfig, load_run_config
from ranges.models import adapter_for
from ranges.poles import collect_windows


def main() -> None:
    cfg = load_run_config(AblationRunConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    arms = configured_ablations(cfg, model)
    windows = collect_windows(cfg.text, tokenizer)
    batches = text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, cfg.text.skip_first, model.device)
    totals = compare(model, adapter, batches, list(arms.values()))
    results = []
    for (name, arm), total in zip(arms.items(), totals, strict=True):
        if not total.positions:
            raise ValueError("Held-out text has no readable next-token positions")
        result = ablation_result(name, arm, arm.ablated_fraction(), total)
        results.append(result.model_dump())
        print(
            f"[{name}] active {result.active_share:.4f}, "
            f"loss {result.loss_intact:.4f} → {result.loss_ablated:.4f}, KL {result.kl_per_position:.4f}",
            flush=True,
        )

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    out = {"config": cfg.model_dump(mode="json"), "ablations": results}
    (cfg.result_dir / "ablation.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
