"""Top-activating text for the neurons of the pruned graphs, as viewer feature files and node labels.

Usage, from the repository root, after scripts/attribution_graphs.py:
  python experiments/attribution-graphs/neuron_examples.py --config experiments/attribution-graphs/config.yaml

- Neurons: every neuron node that `circuit-tracer`'s pruning keeps, in any graph.
- Text: 64-token windows of WikiText-2 validation and of GSM8K train solutions, read by the intact model.
- A neuron's activation on a token is |value - median|, its distance from the fill the gate would write. The graph nodes
  carry the signed value - median.
- "writes" are the tokens whose unembedding has the largest dot product with the neuron's down-projection column after
  the final norm's weight (the direct path only).

Writes <result_dir>/features/neurons/<cantor(layer, neuron)>.json in the viewer's feature format, fills each viewer node's
label (`clerp`), and writes neuron_labels.json to the experiment folder.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from jaxtyping import Float, Int
from torch import Tensor

sys.path.insert(0, "scripts")
from attribution_graphs import AttributionGraphsConfig  # noqa: E402

from ranges.ablation import load_poles  # noqa: E402
from ranges.config import load_run_config  # noqa: E402
from ranges.models import adapter_for  # noqa: E402

HERE = Path(__file__).parent
WINDOW, EXAMPLES, CONTEXT_BEFORE, CONTEXT_AFTER = 64, 10, 20, 4
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def cantor(layer: int, neuron: int) -> int:
    return (layer + neuron) * (layer + neuron + 1) // 2 + neuron


def corpus_windows(tokenizer, tokens_per_corpus: int) -> Int[Tensor, "window token"]:
    wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision=WIKITEXT_REVISION, split="validation")["text"])
    math = "\n\n".join(f"Question: {row['question']}\nAnswer: {row['answer']}" for row in load_dataset("openai/gsm8k", "main", split="train").select(range(400)))
    windows = []
    for text in (wiki, math):
        ids = tokenizer(text[: tokens_per_corpus * 6], add_special_tokens=False).input_ids[:tokens_per_corpus]
        ids = torch.tensor(ids[: len(ids) // WINDOW * WINDOW]).view(-1, WINDOW)
        windows.append(ids)
    return torch.cat(windows)


@torch.no_grad()
def neuron_offsets(model, windows, neurons: dict[int, list[int]], median: Float[Tensor, "layer neuron"]) -> dict[int, Tensor]:
    """|value - median| of the chosen neurons, per layer: window x token x chosen neuron."""
    found = {layer: [] for layer in neurons}

    def hook(layer: int):
        chosen = torch.tensor(neurons[layer], device=model.device)

        def record(_module, args):
            values = args[0][..., chosen].float()
            found[layer].append((values - median[layer, chosen]).abs().cpu())

        return record

    handles = [model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook(layer)) for layer in neurons]
    try:
        for batch in windows.split(16):
            model(input_ids=batch.to(model.device))
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(parts) for layer, parts in found.items()}


def feature_file(offsets: Float[Tensor, "window token"], windows, tokenizer, writes: list[str], avoids: list[str]) -> dict:
    best_per_window, position = offsets.max(1)
    examples = []
    for window in best_per_window.argsort(descending=True)[:EXAMPLES].tolist():
        at = int(position[window])
        start, stop = max(0, at - CONTEXT_BEFORE), min(WINDOW, at + CONTEXT_AFTER + 1)
        examples.append({
            "tokens": [tokenizer.decode([t]) for t in windows[window, start:stop].tolist()],
            "tokens_acts_list": [round(v, 4) for v in offsets[window, start:stop].tolist()],
            "train_token_ind": at - start,
            "is_repeated_datapoint": False,
        })
    return {
        "examples_quantiles": [{"quantile_name": "Top activations (|value - median|)", "examples": examples}],
        "top_logits": writes, "bottom_logits": avoids,
        "act_min": 0.0, "act_max": round(float(offsets.max()), 4),
    }


def label(layer: int, neuron: int, feature: dict) -> str:
    peaks = Counter(example["tokens"][example["train_token_ind"]] for example in feature["examples_quantiles"][0]["examples"])
    reads = ", ".join(repr(token) for token, _ in peaks.most_common(3))
    writes = ", ".join(repr(token) for token in feature["top_logits"][:3])
    return f"L{layer}/N{neuron} peaks on {reads}; writes {writes}"


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    poles = load_poles(cfg.gate.thresholds, cfg.gate.low, cfg.gate.high, model.device, cfg.gate.replacement)
    median = poles.replacement.float()

    chosen: set[tuple[int, int]] = set()
    for nodes_path in sorted((cfg.result_dir / "graphs").glob("*/*/nodes.json")):
        for node in json.loads(nodes_path.read_text()):
            if node["kind"] == "neuron" and node["kept_after_pruning"]:
                chosen.add((node["layer"], node["neuron"]))
    neurons: dict[int, list[int]] = {}
    for layer, neuron in sorted(chosen):
        neurons.setdefault(layer, []).append(neuron)
    print(f"[examples] {len(chosen)} neurons over {len(neurons)} layers", flush=True)

    windows = corpus_windows(tokenizer, 24_000)
    offsets = neuron_offsets(model, windows, neurons, median)
    unembed = model.lm_head.weight.float()
    final_norm = model.model.norm.weight.float()
    folder = cfg.result_dir / "features" / "neurons"
    folder.mkdir(parents=True, exist_ok=True)
    labels = {}
    for layer, layer_neurons in neurons.items():
        columns = model.model.layers[layer].mlp.down_proj.weight[:, layer_neurons].float().T * final_norm
        direct = columns @ unembed.T
        for index, neuron in enumerate(layer_neurons):
            writes = [tokenizer.decode([t]) for t in direct[index].topk(8).indices.tolist()]
            avoids = [tokenizer.decode([t]) for t in (-direct[index]).topk(8).indices.tolist()]
            feature = feature_file(offsets[layer][:, :, index], windows, tokenizer, writes, avoids)
            (folder / f"{cantor(layer, neuron)}.json").write_text(json.dumps(feature))
            labels[f"{layer}/{neuron}"] = label(layer, neuron, feature)

    for viewer_path in sorted((cfg.result_dir / "viewer").glob("*--*.json")):
        graph = json.loads(viewer_path.read_text())
        for node in graph["nodes"]:
            if node["feature_type"] == "cross layer transcoder":
                layer, neuron = int(node["layer"]), int(node["node_id"].split("_")[1])
                node["clerp"] = labels.get(f"{layer}/{neuron}", f"L{layer}/N{neuron}")
        viewer_path.write_text(json.dumps(graph))
    (HERE / "neuron_labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    print(f"[examples] wrote {len(labels)} feature files and labels", flush=True)
    print("examples done", flush=True)


if __name__ == "__main__":
    main()
