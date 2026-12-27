"""Train the comparison arm: a map per layer after the top-k MLP neurons (Shabalin and Piotrowski). GPU.

    python scripts/train_output_map.py --config experiments/trained-map/train_map.yaml

See `ranges.output_map` and `ranges.map_training`. The last `validation_windows` windows of each corpus are held out to
pick the saved step. Writes to runs/<run_id>/:
- `output_maps.safetensors`: `weight` [layer, d_model, d_model], `bias` [layer, d_model], `layers`. Score it with a
  `top_k` arm whose `output_map` names this file.
- `training.json`: the config, every step and every validation KL.
"""

import random
import sys
import time

import torch

from ranges.ablation import TopKAblation, zero_fill
from ranges.artifacts import write_json
from ranges.batching import text_batches
from ranges.config import OutputMapRunConfig, load_run_config
from ranges.corpus import collect_windows
from ranges.map_training import train_output_maps
from ranges.model import load_model
from ranges.output_map import OutputMaps


def main() -> None:
    cfg = load_run_config(OutputMapRunConfig, sys.argv[1:])
    started = time.time()
    model, tokenizer = load_model(cfg.model, cfg.device)
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    maps = OutputMaps(layers, model.config.hidden_size).to(model.device)
    ablation = TopKAblation(cfg.training.k, layers, zero_fill(model, layers, cfg.writer), cfg.writer, maps)

    training, validation = [], []
    held_out = cfg.training.validation_windows
    for windows in collect_windows(cfg.text, tokenizer).values():
        training += windows[:-held_out]
        validation += windows[-held_out:]
    random.Random(cfg.seed).shuffle(training)

    def as_batches(windows: list[list[int]]):
        return list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, model.device))

    cfg.result_dir.mkdir(parents=True, exist_ok=True)

    def save_best(step: int, kl: float) -> None:
        maps.save(
            cfg.result_dir / "output_maps.safetensors", {"step": str(step), "validation_kl": str(kl), "k": str(cfg.training.k)}
        )

    steps, validated = train_output_maps(model, ablation, as_batches(training), as_batches(validation), cfg.training, save_best)
    seconds = time.time() - started
    best_step = min(validated, key=validated.__getitem__)
    write_json(
        cfg.result_dir / "training.json",
        {
            "config": cfg.model_dump(mode="json"),
            "seconds": seconds,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
            "best_step": best_step,
            "validation_kl": validated,
            "steps": [step.model_dump() for step in steps],
        },
    )
    print(f"[total] {seconds:.0f}s, best step {best_step}, validation kl {validated[best_step]:.4f}")


if __name__ == "__main__":
    main()
