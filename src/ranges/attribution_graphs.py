"""Pruned attribution graphs of MLP neurons, made and drawn by `circuit-tracer`, for its local viewer.

Arms (each a set of nodes that `circuit-tracer` treats as transcoder features, see `neuron_graphs`):
- Intact: every neuron is a node, or the `top_k` largest |value - fill| of each token and layer. The model runs unchanged.
  Whatever the dropped neurons write lands in the error nodes.
- Gate, intact forward: the band gate's kept values are the nodes. The model runs unchanged, so the error nodes hold what
  the gate replaced. This is the usual replacement-model graph and the one the earlier replacement scores measured.
- Gate, gated forward: the same nodes, but the gate also acts in the forward pass. The graph then explains the gated
  model's own output, and its error is zero up to rounding.

Every arm fills the replaced or dropped neurons with the same calibration medians, so a kept neuron has the same strength,
value minus median, in every arm. A neuron that is a node in the intact graph and not in the gate graph is one the gate
replaced.

A long prompt can limit nodes to its last part (`first`): the MLP outputs before it are error nodes. The token nodes and
the attention from those positions stay in the graph.

Graphs keep at most `max_nodes` nodes. The nodes are chosen by their influence in the full graph (`full_graph_credit`),
and the rest go to the error nodes (`LimitedTranscoders`), so the scores stay honest. `circuit-tracer`'s own pruning then
picks the nodes and edges that the viewer draws.

Needs `circuit-tracer`, which is not a dependency of this package.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from circuit_tracer import attribute
from circuit_tracer.attribution.context_nnsight import AttributionContext
from circuit_tracer.graph import Graph, prune_graph
from circuit_tracer.transcoder import TranscoderSet
from circuit_tracer.utils.create_graph_files import create_graph_files
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from .ablation import MeanAblation, Poles
from .models import ModelAdapter
from .neuron_graphs import (
    GraphScore,
    LimitedTranscoders,
    NeuronValues,
    all_layers,
    band_transcoders,
    full_graph_credit,
    graph_score,
    neuron_transcoder_set,
    replacement_model,
)

NodeIndex = Int[Tensor, "node 3"]


def grouped_feature_scores(self: AttributionContext, layer: int, grads: Float[Tensor, "batch position d_model"]) -> None:
    """`AttributionContext.compute_feature_attributions` with the same result, grouped by position.

    The library gathers each node's gradient row before the product, a batch x nodes x d_model tensor per layer and
    backward pass. With hundreds of thousands of neuron nodes that copy dominates the run time (hours on a T4). One
    matrix product per position gives the same rows. tests/test_attribution_graphs.py checks the two agree.
    """
    node_layers, node_positions = self.decoder_locations
    in_layer = node_layers == layer
    if not in_layer.any():
        return
    writes = self.decoder_vecs[in_layer]
    rows = self.encoder_to_decoder_map[in_layer]
    positions = node_positions[in_layer]
    grads = grads.to(writes.dtype)
    for position in positions.unique().tolist():
        here = positions == position
        self._batch_buffer[rows[here]] += writes[here] @ grads[:, position].T


@contextmanager
def grouped_scores() -> Iterator[None]:
    """Every attribution inside uses `grouped_feature_scores`."""
    original = AttributionContext.compute_feature_attributions
    AttributionContext.compute_feature_attributions = grouped_feature_scores
    try:
        yield
    finally:
        AttributionContext.compute_feature_attributions = original
"""One row per node: (layer, token position, neuron)."""


def keep_all(values: NeuronValues) -> Bool[Tensor, "token neuron"]:
    return torch.ones_like(values, dtype=torch.bool)


def keep_largest_offsets(k: int, fill: Float[Tensor, " neuron"]):
    """The `k` values of each token that lie furthest from their neuron's fill."""

    def rule(values: NeuronValues) -> Bool[Tensor, "token neuron"]:
        offsets = (values - fill.to(values.dtype)).abs()
        chosen = offsets.topk(min(k, values.shape[-1]), dim=-1).indices
        return torch.zeros_like(values, dtype=torch.bool).scatter_(-1, chosen, True)

    return rule


def intact_transcoders(
    model: Qwen3ForCausalLM, fill: Float[Tensor, "layer neuron"], top_k: int | None, first: int = 0
) -> TranscoderSet:
    """Every neuron as a node (`top_k` None), or the `top_k` furthest from the fill at each token and layer.

    No node before position `first`.
    """
    layers = all_layers(model)
    rules = [from_position(keep_all if top_k is None else keep_largest_offsets(top_k, fill[layer]), first) for layer in layers]
    return neuron_transcoder_set(model, rules, fill)


def from_position(rule, first: int):
    """The same rule, with no node before position `first`. Those MLP outputs go to the error nodes."""

    def limited(values: NeuronValues) -> Bool[Tensor, "token neuron"]:
        kept = rule(values)
        kept[:first] = False
        return kept

    return limited


def band_transcoders_from(model: Qwen3ForCausalLM, poles: Poles, first: int) -> TranscoderSet:
    """`band_transcoders` with no node before position `first`."""
    transcoders = band_transcoders(model, poles)
    for layer in all_layers(model):
        transcoders[layer].keep = from_position(transcoders[layer].keep, first)
    return transcoders


@contextmanager
def gated_forward(model: Qwen3ForCausalLM, adapter: ModelAdapter, poles: Poles) -> Iterator[None]:
    """The band gate acts in the forward pass, as in the benchmarks: every layer, every token."""
    with MeanAblation(poles, list(all_layers(model))).applied(model, adapter):
        yield


class RankedGraph(BaseModel, arbitrary_types_allowed=True):
    graph: Graph
    full: GraphScore
    """Scores of the graph with every kept neuron as a node."""
    limited: GraphScore
    """Scores of the graph with the `max_nodes` most influential nodes, the rest counted as error."""
    kept_nodes: NodeIndex
    """Every kept neuron of the arm, before the node limit."""
    full_credit: Float[Tensor, " node"]
    """Influence of each kept neuron on the targets in the full graph, in the order of `kept_nodes`."""


def ranked_graph(
    model: Qwen3ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    transcoders: TranscoderSet,
    tokens: Int[Tensor, " token"],
    targets: Int[Tensor, " target"],
    max_nodes: int,
    batch_size: int,
) -> RankedGraph:
    """The graph of the `max_nodes` nodes with the most influence in the full graph. All other kept neurons are error."""
    with grouped_scores():
        full, kept_nodes, full_credit = full_graph_credit(model, tokenizer, transcoders, tokens, batch_size, targets, verbose=True)
        offered = transcoders
        if len(kept_nodes) > max_nodes:
            best = full_credit.argsort(descending=True)[:max_nodes]
            offered = LimitedTranscoders(transcoders, kept_nodes[best])
        wrapped = replacement_model(model, tokenizer, offered)
        graph = attribute(tokens, wrapped, attribution_targets=targets, batch_size=batch_size)
    return RankedGraph(
        graph=graph,
        full=full,
        limited=graph_score(graph, len(kept_nodes)),
        kept_nodes=kept_nodes.cpu(),
        full_credit=full_credit.cpu(),
    )


class GraphNode(BaseModel):
    """One node of a graph, as the viewer shows it. `neuron` is None for error, token and logit nodes."""

    kind: str
    layer: int | None
    position: int
    neuron: int | None
    activation: float | None
    influence: float
    """`circuit-tracer`'s cumulative influence score: the share of all influence held by this node and those above it."""
    node_influence: float
    """Influence of this node alone on the targets, from `compute_node_influence`."""
    kept_after_pruning: bool


def graph_nodes(graph: Graph, node_threshold: float, edge_threshold: float) -> list[GraphNode]:
    """Every node of `graph`, with the pruning decision of `circuit-tracer` at these thresholds."""
    from circuit_tracer.graph import compute_node_influence

    node_mask, _, cumulative = prune_graph(graph, node_threshold, edge_threshold)
    logit_weights = torch.zeros(graph.adjacency_matrix.shape[0])
    logit_weights[-len(graph.logit_targets) :] = graph.logit_probabilities.cpu()
    alone = compute_node_influence(graph.adjacency_matrix.cpu(), logit_weights)
    n_features, n_layers, n_positions = len(graph.selected_features), graph.cfg.n_layers, graph.n_pos
    errors_end = n_features + n_layers * n_positions
    tokens_end = errors_end + n_positions
    nodes = []
    for index in range(len(cumulative)):
        common = {"influence": float(cumulative[index]), "node_influence": float(alone[index]), "kept_after_pruning": bool(node_mask[index])}
        if index < n_features:
            feature = graph.selected_features[index]
            layer, position, neuron = graph.active_features[feature].tolist()
            nodes.append(GraphNode(kind="neuron", layer=layer, position=position, neuron=neuron,
                                   activation=float(graph.activation_values[feature]), **common))
        elif index < errors_end:
            layer, position = divmod(index - n_features, n_positions)
            nodes.append(GraphNode(kind="error", layer=layer, position=position, neuron=None, activation=None, **common))
        elif index < tokens_end:
            nodes.append(GraphNode(kind="token", layer=None, position=index - errors_end, neuron=None, activation=None, **common))
        else:
            nodes.append(GraphNode(kind="logit", layer=n_layers, position=n_positions - 1, neuron=None, activation=None, **common))
    return nodes


def write_viewer_files(graph: Graph, slug: str, folder: Path, scan: str, node_threshold: float, edge_threshold: float) -> None:
    """`circuit-tracer`'s pruned JSON for its viewer, plus the entry in `graph-metadata.json`."""
    create_graph_files(graph, slug, str(folder), scan_name=scan, node_threshold=node_threshold, edge_threshold=edge_threshold)
