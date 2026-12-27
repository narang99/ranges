"""Pruned attribution graphs per prompt and arm, saved whole and as `circuit-tracer` viewer files.

Reads the prompts that `experiments/attribution-graphs/prompt_checks.py` wrote. For each prompt and arm it saves, under
`<result_dir>/graphs/<prompt>/<arm>/`:
- `graph.pt`: `circuit-tracer`'s Graph, before pruning (`Graph.from_pt`; needs `circuit-tracer` to unpickle its config).
- `graph.safetensors` + `graph.json`: the same graph as plain tensors and strings, readable with `safetensors` alone.
- `nodes.json`: every node of the graph with its layer, position, neuron, activation, influence and the pruning decision.
- `full_credit.safetensors`: every kept neuron of the arm and its influence in the full graph, before the node limit.
and the viewer JSON `<result_dir>/viewer/<prompt>--<arm>--<variant>.json` for each pruning variant in the config. One line per graph goes to `scores.jsonl`.

Runs in an environment that has `circuit-tracer`. A rerun skips finished graphs.
"""

import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field
from safetensors.torch import save_file
from transformers import PreTrainedTokenizerBase

from ranges.ablation import load_poles
from ranges.attribution_graphs import (
    band_transcoders_from,
    gated_forward,
    graph_nodes,
    intact_transcoders,
    ranked_graph,
    write_viewer_files,
)
from ranges.config import BandArm, Gsm8k, RunConfig, Section, load_run_config
from ranges.models import adapter_for

Arm = Literal["intact", "gate", "gate-forward"]


class CapitalQuestion(Section):
    city: str
    state: str
    capital: str


class AttributionGraphsConfig(RunConfig):
    """Settings of `experiments/attribution-graphs`, shared by its prompt checks and by this script."""

    gate: BandArm
    capital_templates: dict[str, str] = Field(description="Name to template; `{city}` or `{state}` is filled in.")
    capitals: list[CapitalQuestion]
    capital_graph_order: list[tuple[str, str]] = Field(
        description="(template, city) in order of preference. The first that the intact model answers is graphed."
    )
    gsm8k: Gsm8k
    gsm8k_question: str = Field(description="A phrase that picks one item of the benchmark's sample.")
    shot_subsets: list[list[int]] = Field(
        description="Subsets of the benchmark's shots (indices, in order) to try for the GSM8K graph prompt. The shortest that"
        " reproduces the divergence is graphed."
    )
    max_new_tokens: int = 256
    arms: list[Arm]
    intact_top_k: dict[str, int | None] = Field(description="Per prompt: None, every neuron a node; k, the k furthest from the fill.")
    nodes_from_question: dict[str, bool] = Field(
        default_factory=dict, description="Per prompt: True, neuron nodes only from the last 'Question:' on; the shots are error."
    )
    max_nodes: int = Field(7500, gt=0)
    node_threshold: float = Field(0.8, description="Pruning for the node counts and `nodes.json`: circuit-tracer's default.")
    edge_threshold: float = 0.98
    viewer_variants: dict[str, tuple[float, float]] = Field(
        description="Name to (node, edge) thresholds of the viewer files. The default thresholds keep millions of edges here."
    )
    attribution_batch: dict[str, int] = Field(
        description="Per prompt: nodes whose incoming edges one backward pass finds. Long prompts need small batches."
    )

    @property
    def prompts_path(self) -> Path:
        return self.result_dir / "graph_prompts.json"


def graph_tokens(tokenizer: PreTrainedTokenizerBase, ids: list[int]) -> list[int]:
    """The tokens `circuit-tracer` attributes: a special token in front, as its `ensure_tokenized` adds."""
    if ids[0] in tokenizer.all_special_ids:
        return ids
    special = next(filter(None, [tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id]))
    return [special, *ids]


def save_plain_graph(graph, folder: Path) -> None:
    """The Graph without pickles: tensors in safetensors, strings in JSON."""
    save_file(
        {
            "adjacency_matrix": graph.adjacency_matrix.float().contiguous(),
            "active_features": graph.active_features.contiguous(),
            "selected_features": graph.selected_features.contiguous(),
            "activation_values": graph.activation_values.float().contiguous(),
            "input_tokens": graph.input_tokens.cpu().contiguous(),
            "logit_token_ids": graph.logit_token_ids.cpu().contiguous(),
            "logit_probabilities": graph.logit_probabilities.float().cpu().contiguous(),
        },
        folder / "graph.safetensors",
    )
    described = {
        "input_string": graph.input_string,
        "logit_targets": [target.token_str for target in graph.logit_targets],
        "n_layers": graph.cfg.n_layers,
        "n_pos": graph.n_pos,
        "n_features": len(graph.selected_features),
        "node_order": "selected features, then error nodes (layer major, position minor), then token nodes, then logit nodes",
        "adjacency": "adjacency_matrix[target, source]: the direct effect of source on target",
    }
    (folder / "graph.json").write_text(json.dumps(described, indent=2) + "\n")


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    model.requires_grad_(False)
    poles = load_poles(cfg.gate.thresholds, cfg.gate.low, cfg.gate.high, model.device, cfg.gate.replacement)
    fill = poles.replacement.to(model.dtype)
    prompts = json.loads(cfg.prompts_path.read_text())
    viewer = cfg.result_dir / "viewer"
    viewer.mkdir(parents=True, exist_ok=True)
    scores_path = cfg.result_dir / "scores.jsonl"
    done = {(row["prompt"], row["arm"]) for row in map(json.loads, scores_path.read_text().splitlines())} if scores_path.exists() else set()

    for name, prompt in prompts.items():
        tokens = torch.tensor(prompt["graph_tokens"], device=model.device)
        targets = torch.tensor(prompt["target_ids"], device=model.device)
        for arm in cfg.arms:
            if (name, arm) in done:
                continue
            started = time.time()
            folder = cfg.result_dir / "graphs" / name / arm
            folder.mkdir(parents=True, exist_ok=True)
            first = prompt.get("question_start", 0) if cfg.nodes_from_question.get(name, False) else 0
            if arm == "intact":
                transcoders = intact_transcoders(model, fill, cfg.intact_top_k.get(name), first)
            else:
                transcoders = band_transcoders_from(model, poles, first)
            with gated_forward(model, adapter, poles) if arm == "gate-forward" else nullcontext():
                ranked = ranked_graph(model, tokenizer, transcoders, tokens, targets, cfg.max_nodes, cfg.attribution_batch[name])
            graph = ranked.graph
            graph.to("cpu")
            graph.to_pt(str(folder / "graph.pt"))
            save_plain_graph(graph, folder)
            save_file({"kept_nodes": ranked.kept_nodes.contiguous(), "full_credit": ranked.full_credit.float().contiguous()},
                      folder / "full_credit.safetensors")
            nodes = graph_nodes(graph, cfg.node_threshold, cfg.edge_threshold)
            (folder / "nodes.json").write_text(json.dumps([node.model_dump() for node in nodes]) + "\n")
            slug = f"{name}--{arm}"
            viewer_sizes = {}
            for variant, (node_threshold, edge_threshold) in cfg.viewer_variants.items():
                write_viewer_files(graph, f"{slug}--{variant}", viewer, "./neuron-features", node_threshold, edge_threshold)
                drawn = json.loads((viewer / f"{slug}--{variant}.json").read_text())
                viewer_sizes[variant] = {"nodes": len(drawn["nodes"]), "edges": len(drawn["links"])}
            pruned = [node for node in nodes if node.kept_after_pruning]
            row = {
                "prompt": name, "arm": arm, "full": ranked.full.model_dump(), "limited": ranked.limited.model_dump(),
                "pruned_neurons": sum(node.kind == "neuron" for node in pruned),
                "pruned_errors": sum(node.kind == "error" for node in pruned),
                "viewer": viewer_sizes,
                "targets": [target.token_str for target in graph.logit_targets],
                "target_probabilities": graph.logit_probabilities.tolist(),
                "intact_top_k": cfg.intact_top_k.get(name) if arm == "intact" else None,
                "first_node_position": first,
                "seconds": round(time.time() - started, 1),
            }
            with scores_path.open("a") as file:
                file.write(json.dumps(row) + "\n")
            print(f"[{name} {arm}] full: replacement {ranked.full.replacement:.3f}, completeness {ranked.full.completeness:.3f}, "
                  f"{ranked.full.nodes} nodes | limited: replacement {ranked.limited.replacement:.3f}, completeness "
                  f"{ranked.limited.completeness:.3f}, {ranked.limited.nodes} nodes | pruned {row['pruned_neurons']} neurons, "
                  f"viewer {viewer_sizes} | {row['seconds']} s", flush=True)
            del ranked, graph
            torch.cuda.empty_cache()
    print("graphs done", flush=True)


if __name__ == "__main__":
    main()
