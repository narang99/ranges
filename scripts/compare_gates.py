"""Seed agreement and merged ranges of saved gates on intact held-out activations. GPU.

    python scripts/compare_gates.py --config experiments/multi-interval-thresholds/compare.yaml

- Per run and layer: active share, share kept only by pairs, closed pairs, and disjoint ranges per neuron.
- Per compared pair of runs: per-neuron Jaccard of the full keep mask and of the cells kept only by pairs.
  Neurons where both pair-only masks are empty are counted apart.
- p75 readout: neurons whose two-tail upper threshold sits below their p75. Does a pairs run split that region?
- Writes results_dir/<run_id>/comparison.json.
"""

import json
import sys
from statistics import median

import torch
from safetensors.torch import load_file

from ranges.ablation import text_batches
from ranges.config import GateComparisonConfig, load_run_config
from ranges.intervals import LayerGate, disjoint_ranges, keep_masks, per_neuron_jaccard, percentile_of
from ranges.models import adapter_for
from ranges.poles import collect_windows, read_neurons

PERCENTILE_BINS = 10


@torch.no_grad()
def held_out_activations(model, adapter, batches, layer: int, writer) -> torch.Tensor:
    """[token, neuron] at real tokens, in the model's dtype on the GPU, so masks match the training gate."""
    rows = []
    for batch in batches:
        a = read_neurons(model, adapter, layer, batch.input_ids, batch.attention_mask, writer)
        rows.append(a[batch.attention_mask.bool()])
    return torch.cat(rows)


def layer_gate(record: dict[str, torch.Tensor], layer: int, device) -> LayerGate:
    row = record["layers"].tolist().index(layer)
    neurons = record["lo"].shape[-1]
    empty = torch.empty(0, neurons)
    pairs_low = record["pair_lo"][:, row] if "pair_lo" in record else empty
    pairs_high = record["pair_hi"][:, row] if "pair_hi" in record else empty
    return LayerGate(*(t.float().to(device) for t in (record["lo"][row], record["hi"][row], pairs_low, pairs_high)))


def ranges_per_neuron(gate: LayerGate) -> list[list[tuple[float, float]]]:
    low, high = gate.low.tolist(), gate.high.tolist()
    pairs = list(zip(gate.pairs_low.T.tolist(), gate.pairs_high.T.tolist()))
    return [disjoint_ranges(lo, hi, list(zip(pl, ph))) for lo, hi, (pl, ph) in zip(low, high, pairs)]


def range_summary(ranges: list[list[tuple[float, float]]], sorted_acts: torch.Tensor) -> dict:
    """Counts of disjoint ranges, and where they sit and how wide they are in percentile units."""
    counts = [len(r) for r in ranges]
    centers, widths = [], []
    for neuron, neuron_ranges in enumerate(ranges):
        if not neuron_ranges:
            continue
        bounds = torch.tensor(neuron_ranges, device=sorted_acts.device).flatten()[None]
        pct = percentile_of(sorted_acts[neuron : neuron + 1], bounds)[0].view(-1, 2)
        centers += pct.mean(-1).tolist()
        widths += (pct[:, 1] - pct[:, 0]).tolist()
    histogram = torch.histc(torch.tensor(centers), bins=PERCENTILE_BINS, min=0, max=1).int().tolist() if centers else []
    return {
        "neurons_with_ranges": sum(c > 0 for c in counts),
        "neurons_with_two_or_more": sum(c > 1 for c in counts),
        "ranges": sum(counts),
        "range_center_percentile_histogram": histogram,
        "median_range_width_percentile": median(widths) if widths else None,
    }


def jaccard_summary(first: torch.Tensor, second: torch.Tensor) -> dict:
    jaccard, both_empty = per_neuron_jaccard(first, second)
    defined = jaccard[~both_empty]
    return {
        "both_empty": int(both_empty.sum()),
        "neurons": int((~both_empty).sum()),
        "mean": float(defined.mean()) if len(defined) else None,
        "median": float(defined.median()) if len(defined) else None,
    }


def main() -> None:
    cfg = load_run_config(GateComparisonConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    model.requires_grad_(False)
    layers = cfg.layers.layers(model.config.num_hidden_layers)
    windows = collect_windows(cfg.text, tokenizer)
    batches = list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, 0, model.device))
    records = {name: load_file(str(path)) for name, path in cfg.runs.items()}

    per_layer = []
    for layer in layers:
        acts = held_out_activations(model, adapter, batches, layer, cfg.writer)
        sorted_acts = acts.T.float().cpu().sort(-1).values.contiguous()  # on the CPU: next to the model it does not fit an L4
        gates = {name: layer_gate(record, layer, model.device) for name, record in records.items()}
        masks = {name: tuple(m.cpu() for m in keep_masks(acts, gate)) for name, gate in gates.items()}
        runs = {}
        for name, gate in gates.items():
            kept, pair_only = masks[name]
            ranges = ranges_per_neuron(gate) if len(gate.pairs_low) else [[] for _ in gate.low]
            runs[name] = {
                "active_share": float(kept.float().mean()),
                "pair_only_share": float(pair_only.float().mean()),
                "neurons_with_meaningful_pair_coverage": int((pair_only.float().mean(0) >= cfg.min_pair_coverage).sum()),
                "closed_pairs": float((gate.pairs_low >= gate.pairs_high).float().mean()) if len(gate.pairs_low) else None,
                **range_summary(ranges, sorted_acts),
            }
        comparisons = {}
        for first, second in cfg.comparisons:
            (kept_1, pairs_1), (kept_2, pairs_2) = masks[first], masks[second]
            meaningful = (pairs_1.float().mean(0) >= cfg.min_pair_coverage) & (pairs_2.float().mean(0) >= cfg.min_pair_coverage)
            comparisons[f"{first} vs {second}"] = {
                "keep_jaccard": jaccard_summary(kept_1, kept_2),
                "pair_only_jaccard": jaccard_summary(pairs_1, pairs_2),
                "pair_only_jaccard_meaningful": jaccard_summary(pairs_1[:, meaningful], pairs_2[:, meaningful]),
            }
        readout = p75_readout(cfg, gates, sorted_acts) if cfg.two_tail else None
        per_layer.append({"layer": layer, "tokens": len(acts), "runs": runs, "comparisons": comparisons, "p75": readout})
        print(f"[layer {layer}] " + json.dumps({"runs": runs, "comparisons": comparisons, "p75": readout}), flush=True)
        del acts, sorted_acts, masks

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    out = {"config": cfg.model_dump(mode="json"), "layers": per_layer}
    (cfg.result_dir / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[saved] {cfg.result_dir}/comparison.json")


def p75_readout(cfg: GateComparisonConfig, gates: dict[str, LayerGate], sorted_acts: torch.Tensor) -> dict:
    """Neurons whose two-tail `hi` sits below their held-out p75, and how each pairs run treats the region above it."""
    two_tail = gates[cfg.two_tail]
    hi_pct = percentile_of(sorted_acts, two_tail.high[:, None])[:, 0]
    selected = (hi_pct < 0.75).nonzero()[:, 0].tolist()
    out = {"selected": len(selected), "runs": {}}
    for name, gate in gates.items():
        if not len(gate.pairs_low):
            continue
        ranges = ranges_per_neuron(gate)
        tail_raised = (gate.high > two_tail.high).cpu()
        split = [any(a >= float(two_tail.high[n]) for a, _ in ranges[n]) for n in selected]
        any_range = [bool(r) for r in ranges]
        out["runs"][name] = {
            "selected_with_tail_above_two_tail_hi": int(tail_raised[selected].sum()) if selected else 0,
            "selected_split": sum(split),
            "selected_with_any_range": sum(any_range[n] for n in selected),
            "all_with_any_range_share": sum(any_range) / len(any_range),
        }
    return out


if __name__ == "__main__":
    main()
