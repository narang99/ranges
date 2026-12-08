"""Band thresholds per neuron, learned by gradient descent on a frozen model. GPU.

    python scripts/train_bands.py --config experiments/learned-thresholds/train.yaml

- See `ranges.learned_bands`. Needs a poles.py run with the start band and the replacement (e.g. `p50`).
- Writes results/<run_id>/thresholds.safetensors: `lo`, `hi`, `replacement`, `start_lo`, `start_hi` as [layer, neuron]
  and `layers`. `scripts/ablation.py` scores it with `low: lo`, `high: hi`, `replacement: replacement`.
- With `attention_thresholds`, attention-writer bands are trained in the same passes (one loss, one active share
  over both writers) and saved to results/<run_id>/attention_thresholds.safetensors.
- With `training.snapshot_epochs`, also saves thresholds_epoch<N>.safetensors during training, in the same format.
- Writes results/<run_id>/training.json: the config, every step, and how the thresholds moved per layer.
"""

import json
import random
import sys
import time

import torch

from ranges.ablation import load_poles, text_batches
from ranges.config import BandTrainingRunConfig, load_run_config
from ranges.learned_bands import LearnedBands, save_thresholds, summary, train
from ranges.models import adapter_for
from ranges.poles import collect_windows


def main():
    cfg = load_run_config(BandTrainingRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    poles = load_poles(cfg.thresholds, cfg.low, cfg.high, model.device, cfg.replacement, cfg.writer)
    bands = LearnedBands(
        poles,
        layers,
        cfg.training.eps,
        cfg.training.pairs,
        cfg.training.pair_start_width,
        cfg.init_seed,
        cfg.training.start_open,
    ).to(model.device)
    writers = [bands]
    if cfg.attention_thresholds is not None:
        if cfg.writer != "mlp":
            raise ValueError("attention_thresholds adds attention bands to an MLP run; set writer: mlp")
        attention_poles = load_poles(cfg.attention_thresholds, cfg.low, cfg.high, model.device, cfg.replacement, "attention")
        writers.append(
            LearnedBands(
                attention_poles,
                layers,
                cfg.training.eps,
                cfg.training.pairs,
                cfg.training.pair_start_width,
                cfg.init_seed,
                cfg.training.start_open,
            ).to(model.device)
        )

    windows = collect_windows(cfg.text, tokenizer)
    random.Random(cfg.seed).shuffle(windows)
    batches = list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, cfg.text.skip_first, model.device))
    if not batches:
        raise ValueError("Training text has no readable next-token positions")
    cfg.result_dir.mkdir(parents=True, exist_ok=True)

    def save_snapshot(epochs_done: int) -> None:
        every = cfg.training.snapshot_epochs
        if every is not None and epochs_done % every == 0:
            for writer_bands, prefix in zip(writers, ("", "attention_")):
                save_thresholds(writer_bands, cfg.result_dir / f"{prefix}thresholds_epoch{epochs_done}.safetensors")

    steps = train(model, adapter, writers, batches, cfg.training, save_snapshot)

    save_thresholds(bands, cfg.result_dir / "thresholds.safetensors")
    if len(writers) > 1:
        save_thresholds(writers[1], cfg.result_dir / "attention_thresholds.safetensors")
    out = {
        "config": cfg.model_dump(mode="json"),
        "thresholds": str(cfg.thresholds),
        "start_band": [cfg.low, cfg.high],
        "replacement": cfg.replacement,
        "training": cfg.training.model_dump(),
        "layers": layers,
        "seconds": time.time() - t0,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        "bands": [b.model_dump() for b in summary(bands)],
        "attention_bands": [b.model_dump() for b in summary(writers[1])] if len(writers) > 1 else None,
        "steps": [s.model_dump() for s in steps],
    }
    (cfg.result_dir / "training.json").write_text(json.dumps(out, indent=1))
    for b in out["bands"]:
        print(
            f"[bands] layer {b['layer']}: never ablated {b['never_ablated']}, "
            f"d_lo {b['low_offset_quantiles']}, d_hi {b['high_offset_quantiles']}"
        )
    print(f"[saved] {cfg.result_dir}/thresholds.safetensors")
    print(f"[total] {time.time() - t0:.0f}s, peak {out['peak_memory_gb']}")


if __name__ == "__main__":
    main()
