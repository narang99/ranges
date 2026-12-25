"""Train an output map per layer after top-k MLP neurons, the paper arm of the gate comparison. GPU.

    python scripts/train_topk_correction.py --config experiments/qwen3-sentiment-direction/train_topk300.yaml

- See `ranges.topk`. The last `validation_windows` windows of each corpus are held out to pick the saved step.
- Writes <results_dir>/<run_id>/output_maps.safetensors (`weight` [layer, d_model, d_model], `bias` [layer, d_model])
  and training.json. Score it with a `top_k` arm whose `correction` names that file.
"""

import json
import random
import sys
import time

import torch

from ranges.ablation import text_batches
from ranges.config import TopKTrainingRunConfig, load_run_config
from ranges.models import adapter_for
from ranges.poles import collect_windows
from ranges.topk import OutputMaps, TopKAblation, dropped_fill, train_output_maps


def main() -> None:
    cfg = load_run_config(TopKTrainingRunConfig, sys.argv[1:])
    start = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = list(range(model.config.num_hidden_layers))
    maps = OutputMaps(len(layers), model.config.hidden_size).to(model.device)
    fill = dropped_fill(cfg.training.medians, model, layers)
    ablation = TopKAblation(cfg.training.k, layers, fill, "mlp", maps)

    training, held_out = [], []
    for corpus in cfg.text.corpora:
        windows = collect_windows(cfg.text.model_copy(update={"corpora": [corpus]}), tokenizer)
        training += windows[: -cfg.training.validation_windows]
        held_out += windows[-cfg.training.validation_windows :]
    random.Random(cfg.seed).shuffle(training)

    def as_batches(windows: list[list[int]]):
        return list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, cfg.text.skip_first, model.device))

    cfg.result_dir.mkdir(parents=True, exist_ok=True)

    def save_best(step: int, kl: float) -> None:
        maps.save(cfg.result_dir / "output_maps.safetensors", {"step": str(step), "validation_kl": str(kl), "k": str(ablation.k)})

    steps, validated = train_output_maps(model, adapter, ablation, as_batches(training), as_batches(held_out), cfg.training, save_best)
    out = {
        "config": cfg.model_dump(mode="json"),
        "seconds": time.time() - start,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        "best_step": min(validated, key=validated.__getitem__),
        "validation_kl": validated,
        "steps": [s.model_dump() for s in steps],
    }
    (cfg.result_dir / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[total] {out['seconds']:.0f}s, best step {out['best_step']}, validation kl {min(validated.values()):.4f}, peak {out['peak_memory_gb']}")


if __name__ == "__main__":
    main()
