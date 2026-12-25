"""Learn two thresholds per neuron on a frozen model, from the open start. GPU.

    python scripts/train_bands.py --config experiments/open-start/train.yaml

Needs a `scripts/poles.py` run. Writes to runs/<run_id>/:
- `thresholds.safetensors`: `lo`, `hi`, `replacement` as [layer, neuron], and `layers`;
- `thresholds_epoch<N>.safetensors` during training, with `training.snapshot_every_epochs`;
- `training.json`: the config, every step, and where each layer's thresholds ended.
"""

import random
import sys
import time

import torch

from ranges.artifacts import write_json
from ranges.batching import text_batches
from ranges.config import BandTrainingRunConfig, load_run_config
from ranges.corpus import collect_windows
from ranges.gate import LearnedBands
from ranges.model import load_model
from ranges.thresholds import load_poles
from ranges.training import train


def main() -> None:
    cfg = load_run_config(BandTrainingRunConfig, sys.argv[1:])
    started = time.time()
    model, tokenizer = load_model(cfg.model, cfg.device)
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    bands = LearnedBands(load_poles(cfg.poles, cfg.writer, model.device).select(layers))

    windows = [window for corpus in collect_windows(cfg.text, tokenizer).values() for window in corpus]
    random.Random(cfg.seed).shuffle(windows)
    batches = list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, model.device))
    cfg.result_dir.mkdir(parents=True, exist_ok=True)

    def save_snapshot(epochs_done: int) -> None:
        every = cfg.training.snapshot_every_epochs
        if every is not None and epochs_done % every == 0:
            bands.save(cfg.result_dir / f"thresholds_epoch{epochs_done}.safetensors")

    steps = train(model, bands, batches, cfg.training, save_snapshot)

    bands.save(cfg.result_dir / "thresholds.safetensors")
    seconds = time.time() - started
    peak_memory_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    write_json(
        cfg.result_dir / "training.json",
        {
            "config": cfg.model_dump(mode="json"),
            "seconds": seconds,
            "peak_memory_gb": peak_memory_gb,
            "layers": [layer.model_dump() for layer in bands.summary()],
            "steps": [step.model_dump() for step in steps],
        },
    )
    print(f"[total] {seconds:.0f}s, peak memory {peak_memory_gb} GB")


if __name__ == "__main__":
    main()
