"""Calibrate the 5th, 50th, and 95th percentiles of Qwen3 writer activations."""

import sys

import torch
from safetensors.torch import save_file

from ranges.config import PolesRunConfig, load_run_config
from ranges.models import adapter_for
from ranges.poles import collect_windows, layer_activations, quantiles_per_neuron

QUANTILES = {"p5": 0.05, "p50": 0.50, "p95": 0.95}


def main() -> None:
    cfg = load_run_config(PolesRunConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    windows = collect_windows(cfg.text, tokenizer)
    rows = []
    for layer in layers:
        acts = layer_activations(model, adapter, windows, cfg.text, layer, tokenizer.pad_token_id, cfg.writer)
        rows.append(quantiles_per_neuron(acts, list(QUANTILES.values()), model.device))
        tokens = len(acts)
        print(f"[poles] layer {layer}: {acts.shape[1]} {cfg.writer} channels over {tokens} tokens", flush=True)
        del acts

    tensors = dict(zip(QUANTILES, torch.stack(rows, dim=1).unbind(), strict=True))
    tensors["layers"] = torch.tensor(layers)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, cfg.result_dir / "thresholds.safetensors", metadata={"writer": cfg.writer})
    (cfg.result_dir / "meta.json").write_text(cfg.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
