"""Calibrate the 5th, 50th and 95th percentiles of every neuron's activations. GPU.

    python scripts/poles.py --config experiments/open-start/poles.yaml

The median is the value a replaced activation gets. p5 and p95 give the fixed band, and p95 - p5 is the unit in which
the learned thresholds move. Writes to runs/<run_id>/:
- `thresholds.safetensors`: `p5`, `p50`, `p95` as [layer, neuron], and `layers`;
- `meta.json`: the config.
"""

import sys

import torch

from ranges.artifacts import write_json
from ranges.config import PolesRunConfig, load_run_config
from ranges.corpus import collect_windows
from ranges.model import load_model
from ranges.poles import layer_activations, quantiles_per_neuron
from ranges.thresholds import save_thresholds

QUANTILES = {"p5": 0.05, "p50": 0.50, "p95": 0.95}


def main() -> None:
    cfg = load_run_config(PolesRunConfig, sys.argv[1:])
    model, tokenizer = load_model(cfg.model, cfg.device)
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    windows = [window for corpus in collect_windows(cfg.text, tokenizer).values() for window in corpus]

    poles = []
    for layer in layers:
        activations = layer_activations(model, windows, layer, cfg.writer, tokenizer.pad_token_id, cfg.text.batch_size)
        poles.append(quantiles_per_neuron(activations, list(QUANTILES.values()), model.device))
        print(f"[poles] layer {layer}: [token, neuron] {tuple(activations.shape)}", flush=True)

    write_json(cfg.result_dir / "meta.json", cfg.model_dump(mode="json"))
    by_quantile = dict(zip(QUANTILES, torch.stack(poles, dim=1), strict=True))
    save_thresholds(by_quantile, layers, cfg.writer, cfg.result_dir / "thresholds.safetensors")


if __name__ == "__main__":
    main()
