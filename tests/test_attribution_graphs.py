"""Arms of the attribution graphs, on the tiny random Qwen3 of test_neuron_graphs. Skipped without `circuit-tracer`."""

import pytest
import torch

pytest.importorskip("circuit_tracer")

from circuit_tracer import attribute  # noqa: E402

from ranges.attribution_graphs import (  # noqa: E402
    band_transcoders_from,
    gated_forward,
    grouped_scores,
    graph_nodes,
    intact_transcoders,
    keep_largest_offsets,
    ranked_graph,
)
from ranges.neuron_graphs import band_transcoders, graph_score, replacement_model  # noqa: E402

from test_neuron_graphs import ADAPTER, LAYERS, TOKENS, model, poles, word_tokenizer  # noqa: E402, F401

TARGETS = torch.tensor([3, 11])


def test_keep_largest_offsets_matches_a_sorted_reference():
    values = torch.tensor([[0.1, -2.0, 0.5, 3.0], [1.0, 1.1, 0.9, 1.0]])
    fill = torch.tensor([0.0, 0.0, 0.0, 1.0])
    kept = keep_largest_offsets(2, fill)(values)
    assert kept.tolist() == [[False, True, False, True], [True, True, False, False]]


def test_intact_arm_with_every_neuron_has_no_error(model, poles):
    transcoders = intact_transcoders(model, poles.replacement, None)
    ranked = ranked_graph(model, word_tokenizer(), transcoders, TOKENS, TARGETS, 10_000, 8)
    assert ranked.full.replacement == pytest.approx(1, abs=1e-3)
    assert ranked.limited.replacement == pytest.approx(1, abs=1e-3)


def test_gated_forward_graph_has_no_error_and_the_gated_logits(model, poles):
    """With the gate in the forward pass, the kept neurons and the medians rebuild every MLP output exactly."""
    with torch.no_grad():
        intact = model(input_ids=TOKENS[None]).logits[0, -1]
        with gated_forward(model, ADAPTER, poles):
            gated = model(input_ids=TOKENS[None]).logits[0, -1]
    assert not torch.allclose(intact, gated, atol=1e-3)
    transcoders = band_transcoders(model, poles)
    with gated_forward(model, ADAPTER, poles):
        ranked = ranked_graph(model, word_tokenizer(), transcoders, TOKENS, TARGETS, 10_000, 8)
    expected = gated.softmax(-1)[TARGETS]
    assert torch.allclose(ranked.graph.logit_probabilities.cpu(), expected, atol=1e-5)
    assert ranked.full.replacement == pytest.approx(1, abs=1e-3)
    open_gate = graph_score(attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), attribution_targets=TARGETS, batch_size=8), 0)
    assert open_gate.replacement < 0.999, "without the gate in the forward pass the replaced values are error"


def test_no_nodes_before_the_first_position(model, poles):
    first = 3
    transcoders = band_transcoders_from(model, poles, first)
    ranked = ranked_graph(model, word_tokenizer(), transcoders, TOKENS, TARGETS, 10_000, 8)
    assert int(ranked.kept_nodes[:, 1].min()) >= first
    everywhere = band_transcoders(model, poles)
    assert ranked.full.nodes < ranked_graph(model, word_tokenizer(), everywhere, TOKENS, TARGETS, 10_000, 8).full.nodes


def test_node_limit_keeps_the_most_influential_and_counts_the_rest_as_error(model, poles):
    transcoders = intact_transcoders(model, poles.replacement, None)
    ranked = ranked_graph(model, word_tokenizer(), transcoders, TOKENS, TARGETS, 25, 8)
    assert len(ranked.graph.selected_features) == 25
    best = {tuple(node) for node in ranked.kept_nodes[ranked.full_credit.argsort(descending=True)[:25]].tolist()}
    assert {tuple(node) for node in ranked.graph.active_features[ranked.graph.selected_features].tolist()} == best
    assert ranked.limited.replacement < ranked.full.replacement


def test_graph_nodes_cover_every_node_once(model, poles):
    ranked = ranked_graph(model, word_tokenizer(), band_transcoders(model, poles), TOKENS, TARGETS, 10_000, 8)
    nodes = graph_nodes(ranked.graph, 0.8, 0.98)
    assert len(nodes) == len(ranked.graph.adjacency_matrix)
    assert [n.kind for n in nodes].count("logit") == len(TARGETS)
    assert [n.kind for n in nodes].count("error") == LAYERS * len(TOKENS)
    assert sum(n.node_influence for n in nodes if n.kind != "logit") > 0


@pytest.mark.parametrize("arm", ["intact", "band"])
def test_grouped_feature_scores_match_the_library(model, poles, arm):
    """The band arm keeps a different number of neurons at each position, so its groups need padding."""
    transcoders = intact_transcoders(model, poles.replacement, None) if arm == "intact" else band_transcoders(model, poles)
    library = attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), attribution_targets=TARGETS, batch_size=8)
    with grouped_scores():
        ours = attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), attribution_targets=TARGETS, batch_size=8)
    assert torch.allclose(ours.adjacency_matrix, library.adjacency_matrix, atol=1e-5)
    assert library.adjacency_matrix.abs().sum() > 0
