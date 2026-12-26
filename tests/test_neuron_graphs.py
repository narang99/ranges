"""Neurons as transcoder features, on a tiny random Qwen3. Skipped without `circuit-tracer`."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

pytest.importorskip("circuit_tracer")

from circuit_tracer import attribute  # noqa: E402
from circuit_tracer.graph import compute_influence, normalize_matrix  # noqa: E402

from ranges.ablation import MeanAblation, Poles  # noqa: E402
from ranges.config import Qwen3Model  # noqa: E402
from ranges.models import adapter_for  # noqa: E402
from ranges.neuron_graphs import (  # noqa: E402
    band_transcoders,
    full_graph_credit,
    full_graph_score,
    graph_score,
    limited_graph,
    replacement_model,
    top_k_transcoders,
)
from ranges.topk import OutputMaps, TopKAblation  # noqa: E402

UNITS, LAYERS, WIDTH = 24, 3, 16
ADAPTER = adapter_for(Qwen3Model(dtype="float32"))
TOKENS = torch.tensor([0, 7, 21, 3, 44, 9])


def word_tokenizer() -> PreTrainedTokenizerFast:
    """Token 0 is special, so `circuit-tracer` adds nothing in front of `TOKENS`."""
    vocabulary = {"<pad>": 0} | {f"w{i}": i for i in range(1, 50)}
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<pad>")), pad_token="<pad>")


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=WIDTH, intermediate_size=UNITS, num_hidden_layers=LAYERS, head_dim=8,
                         num_attention_heads=2, num_key_value_heads=2, initializer_range=0.3, tie_word_embeddings=False,
                         architectures=["Qwen3ForCausalLM"])
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


@pytest.fixture
def poles():
    generator = torch.Generator().manual_seed(1)
    fill = 0.02 * torch.randn(LAYERS, UNITS, generator=generator)
    return Poles(list(range(LAYERS)), fill - 0.05, fill + 0.05, fill)


def mlp_inputs_and_outputs(model, ablation=None):
    """Each layer's intact input, and its output when the gate acts on that input."""
    seen = []
    handles = [layer.mlp.register_forward_hook(lambda _m, args, out: seen.append((args[0], out))) for layer in model.model.layers]
    model(input_ids=TOKENS[None])
    for handle in handles:
        handle.remove()
    outputs = []
    for layer, (inputs, _) in zip(model.model.layers, seen):
        if ablation is None:
            outputs.append(layer.mlp(inputs)[0])
        else:
            with ablation.applied(model, ADAPTER):
                outputs.append(layer.mlp(inputs)[0])
    return [inputs[0] for inputs, _ in seen], outputs


def random_maps() -> OutputMaps:
    maps = OutputMaps(LAYERS, WIDTH)
    with torch.no_grad():
        for parameter in maps.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    return maps.requires_grad_(False)


@pytest.mark.parametrize("arm", ["band", "top-k", "top-k with map"])
def test_reconstruction_is_the_output_of_the_gate_we_evaluate(model, poles, arm):
    layers = list(range(LAYERS))
    maps = random_maps() if arm == "top-k with map" else None
    if arm == "band":
        transcoders, ablation = band_transcoders(model, poles), MeanAblation(poles, layers)
    else:
        transcoders = top_k_transcoders(model, 5, poles.replacement, maps)
        ablation = TopKAblation(5, layers, poles.replacement, "mlp", maps)
    inputs, gated = mlp_inputs_and_outputs(model, ablation)
    parts = transcoders.compute_attribution_components(torch.stack(inputs), slice(0, 0))
    assert 0 < len(parts["encoder_vecs"]) < LAYERS * len(TOKENS) * UNITS
    assert torch.allclose(parts["reconstruction"], torch.stack(gated), atol=1e-5)


def test_each_encoder_reads_its_neurons_own_value(model, poles):
    inputs, _ = mlp_inputs_and_outputs(model)
    parts = band_transcoders(model, poles).compute_attribution_components(torch.stack(inputs), slice(0, 0))
    layer, token, neuron = parts["activation_matrix"].indices()
    read = (parts["encoder_vecs"] * torch.stack(inputs)[layer, token]).sum(-1)
    assert torch.allclose(read, parts["activation_matrix"].values() + poles.replacement[layer, neuron], atol=1e-5)


def test_edges_into_a_neuron_add_up_to_its_value(model):
    """Nothing is left out: no fill, no skipped first token. The edges from features, errors and tokens are then complete."""
    transcoders = top_k_transcoders(model, 5, torch.zeros(LAYERS, UNITS))
    wrapped = replacement_model(model, word_tokenizer(), transcoders)
    wrapped.zero_positions = slice(0, 0)
    graph = attribute(TOKENS, wrapped, batch_size=8)
    features = len(graph.selected_features)
    assert features == LAYERS * len(TOKENS) * 5
    assert torch.allclose(graph.adjacency_matrix[:features].sum(1), graph.activation_values, atol=1e-4)


def test_keeping_every_neuron_scores_one(model):
    transcoders = top_k_transcoders(model, UNITS, torch.zeros(LAYERS, UNITS))
    score = graph_score(*limited_graph(model, word_tokenizer(), transcoders, TOKENS, 10_000, 8))
    assert score.replacement == pytest.approx(1, abs=1e-3) and score.completeness == pytest.approx(1, abs=1e-3)


def test_neurons_over_the_limit_become_error(model, poles):
    transcoders = band_transcoders(model, poles)
    full, active = limited_graph(model, word_tokenizer(), transcoders, TOKENS, 10_000, 8)
    limited, same_active = limited_graph(model, word_tokenizer(), transcoders, TOKENS, 20, 8)
    assert active == same_active > 20 and len(limited.selected_features) == 20
    # Per target, the edges of the dropped neurons moved to the error nodes of the same graph.
    n_errors = LAYERS * len(TOKENS)
    logits = -len(full.logit_targets)
    error_full = full.adjacency_matrix[logits:, active : active + n_errors].sum(1)
    error_limited = limited.adjacency_matrix[logits:, 20 : 20 + n_errors].sum(1)
    kept = {tuple(node) for node in limited.active_features.tolist()}
    dropped = torch.tensor([tuple(node) not in kept for node in full.active_features.tolist()])
    assert torch.allclose(error_limited - error_full, full.adjacency_matrix[logits:, :active][:, dropped].sum(1), atol=1e-4)
    library_limit = attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), max_feature_nodes=20, batch_size=8)
    assert graph_score(limited, active).replacement < graph_score(library_limit, active).replacement


@pytest.mark.parametrize("batch_size", [1, 7, 64])
@pytest.mark.parametrize("arm", ["band", "top-k", "top-k with map"])
def test_full_graph_score_is_the_library_score(model, poles, arm, batch_size):
    if arm == "band":
        wide = poles._replace(low=poles.replacement - 0.5, high=poles.replacement + 0.5)
        transcoders = band_transcoders(model, wide)
    else:
        transcoders = top_k_transcoders(model, 5, poles.replacement, random_maps() if arm == "top-k with map" else None)
    library = graph_score(attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), batch_size=8), 0)
    ours = full_graph_score(model, word_tokenizer(), transcoders, TOKENS, batch_size)
    assert 0.02 < library.replacement < 0.98
    assert ours.replacement == pytest.approx(library.replacement, abs=1e-5)
    assert ours.completeness == pytest.approx(library.completeness, abs=1e-5)
    assert ours.nodes == library.nodes


def test_full_graph_score_is_one_when_every_neuron_stays(model):
    transcoders = top_k_transcoders(model, UNITS, torch.zeros(LAYERS, UNITS))
    score = full_graph_score(model, word_tokenizer(), transcoders, TOKENS, 8)
    assert score.replacement == pytest.approx(1, abs=1e-3) and score.completeness == pytest.approx(1, abs=1e-3)


def test_full_graph_credit_is_the_library_influence(model, poles):
    """`circuit-tracer` ranks nodes by the influence that its pruning step computes from the stored graph."""
    transcoders = top_k_transcoders(model, 5, poles.replacement)
    graph = attribute(TOKENS, replacement_model(model, word_tokenizer(), transcoders), batch_size=8)
    weights = torch.zeros(len(graph.adjacency_matrix))
    weights[-len(graph.logit_probabilities) :] = graph.logit_probabilities.cpu()
    library = compute_influence(normalize_matrix(graph.adjacency_matrix), weights)[: len(graph.selected_features)]
    _, nodes, credit = full_graph_credit(model, word_tokenizer(), transcoders, TOKENS, 8)
    assert torch.equal(nodes.cpu(), graph.active_features[graph.selected_features].cpu())
    assert torch.allclose(credit.cpu(), library.cpu(), atol=1e-5)
