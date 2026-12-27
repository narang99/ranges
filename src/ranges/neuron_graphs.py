"""Gated MLP neurons as transcoder features for `circuit-tracer`, and the replacement score of their attribution graphs.

`circuit-tracer` builds the graph and computes the score. This module only makes a sparsified MLP look like a transcoder.

What one layer hands over, per kept neuron and token:
- Strength: the neuron's value minus its fill (the median for the band gates, 0 for the paper's top-k).
- Encoder, what it reads. The neuron is act(gate . x) * (up . x). With the gate's sigmoid frozen at this token, half of the
  value is credited to each factor (the half rule of RelP, arXiv 2601.22594): (sigmoid(g) up + sigmoid(g) u gate) / 2, with
  g = gate . x and u = up . x. Its product with x is exactly the neuron's value. It differs per token, unlike a transcoder's.
- Decoder, what it writes: its column of the down-projection.

The fill of the dropped neurons does not need nodes. The gated output is
  sum over kept (value * column) + sum over dropped (fill * column)
  = sum over all (fill * column) + sum over kept ((value - fill) * column),
so the first sum is one constant per layer: the decoder bias of the layer. As with a transcoder's bias, it is part of the
reconstruction and gets no node.

Node limit: `attribute(max_feature_nodes=n)` drops the other features from the graph without counting them as error, which
raises the score of an arm with many kept neurons. `limited_graph` attributes twice instead. The first pass ranks the
nodes. The second offers only the best n, so whatever the others wrote is part of the error.

Needs `circuit-tracer`, which is not a dependency of this package.
"""

import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
from circuit_tracer import attribute
from circuit_tracer.attribution.context_nnsight import AttributionContext
from circuit_tracer.attribution.targets import AttributionTargets
from circuit_tracer.graph import Graph, compute_graph_scores, normalize_matrix
from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
from circuit_tracer.transcoder import TranscoderSet
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from torch import Tensor, nn
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from .ablation import MeanAblation, Poles, replaced_mask
from .topk import OutputMaps, TopKAblation, dropped_mask

LayerInputs = Float[Tensor, "token d_model"]
NeuronValues = Float[Tensor, "token neuron"]
KeepRule = Callable[[NeuronValues], Bool[Tensor, "token neuron"]]
"""True for each neuron value that stays."""


class NeuronTranscoder(nn.Module):
    """One Qwen3 MLP in the form `circuit-tracer` expects of a transcoder. Shares the MLP's weights."""

    W_skip = None

    def __init__(
        self,
        mlp: nn.Module,
        keep: KeepRule,
        fill: Float[Tensor, " neuron"],
        output_map: Float[Tensor, "d_model d_model"] | None = None,
        output_bias: Float[Tensor, " d_model"] | None = None,
    ):
        super().__init__()
        self.keep = keep
        self.d_transcoder = mlp.down_proj.in_features
        self.up = mlp.up_proj.weight
        self.gate = mlp.gate_proj.weight
        self.register_buffer("fill", fill)
        decoder = mlp.down_proj.weight.T
        if output_map is not None:
            decoder = decoder @ output_map
        bias = fill @ decoder
        self.register_buffer("bias", bias if output_bias is None else bias + output_bias)
        self.register_buffer("decoder", decoder)

    def encode_sparse(
        self, inputs: LayerInputs, zero_positions: slice = slice(0, 1)
    ) -> tuple[Float[Tensor, "token neuron"], Float[Tensor, "node d_model"]]:
        """The kept neurons as a sparse matrix of strengths, and one encoder row per kept neuron, in the same order."""
        gate_input, up_input = F.linear(inputs, self.gate), F.linear(inputs, self.up)
        open_share = torch.sigmoid(gate_input)
        values = open_share * gate_input * up_input
        kept = self.keep(values)
        kept[zero_positions] = False
        nodes = kept.nonzero(as_tuple=True)
        neuron = nodes[1]
        strengths = torch.sparse_coo_tensor(
            torch.stack(nodes), values[nodes] - self.fill[neuron], values.shape, is_coalesced=True
        )
        encoders = (open_share[nodes] / 2)[:, None] * (
            gate_input[nodes][:, None] * self.up[neuron] + up_input[nodes][:, None] * self.gate[neuron]
        )
        return strengths, encoders

    def decode_sparse(
        self, strengths: Float[Tensor, "token neuron"], inputs: LayerInputs | None = None
    ) -> tuple[LayerInputs, Float[Tensor, "node d_model"]]:
        """The gated MLP output, and what each kept neuron writes: its decoder row times its strength."""
        token, neuron = strengths.indices()
        written = self.decoder[neuron] * strengths.values()[:, None]
        output = self.bias.expand(strengths.shape[0], -1).clone().index_add_(0, token, written)
        return output, written


class LimitedTranscoders(TranscoderSet):
    """The same transcoders, with only the `allowed` nodes offered. The rest falls into the error."""

    def __init__(self, full: TranscoderSet, allowed: Int[Tensor, "node 3"]):
        super().__init__(dict(enumerate(full)), full.feature_input_hook, full.feature_output_hook, full.scan_name)
        self.allowed = allowed

    def compute_attribution_components(self, mlp_inputs: Tensor, zero_positions: slice = slice(0, 1)) -> dict[str, Tensor]:
        parts = super().compute_attribution_components(mlp_inputs, zero_positions)
        strengths = parts["activation_matrix"]
        shape = strengths.shape
        nodes = strengths.indices()
        stay = torch.isin(node_number(nodes, shape), node_number(self.allowed.T.to(nodes.device), shape))
        layer, token, _ = nodes[:, ~stay]
        written = parts["decoder_vecs"]
        output = parts["reconstruction"].index_put((layer, token), -written[~stay], accumulate=True)
        return {
            "activation_matrix": torch.sparse_coo_tensor(nodes[:, stay], strengths.values()[stay], shape, is_coalesced=True),
            "reconstruction": output,
            "encoder_vecs": parts["encoder_vecs"][stay],
            "decoder_vecs": written[stay],
            "encoder_to_decoder_map": torch.arange(int(stay.sum()), device=nodes.device),
            "decoder_locations": nodes[:2, stay],
        }


def node_number(nodes: Int[Tensor, "3 node"], shape: torch.Size) -> Int[Tensor, " node"]:
    """One integer per (layer, token, feature)."""
    layer, token, feature = nodes
    return (layer * shape[1] + token) * shape[2] + feature


def band_transcoders(model: Qwen3ForCausalLM, poles: Poles) -> TranscoderSet:
    """The band gate: a value stays outside its neuron's band, or inside one of its kept intervals."""

    def rule(row: int) -> KeepRule:
        pairs = (None, None) if poles.pairs_low is None else (poles.pairs_low[:, row], poles.pairs_high[:, row])
        return lambda values: ~replaced_mask(values, poles.low[row], poles.high[row], *pairs)

    return neuron_transcoder_set(model, [rule(poles.row(layer)) for layer in all_layers(model)], poles.replacement)


def top_k_transcoders(
    model: Qwen3ForCausalLM, k: int, fill: Float[Tensor, "layer neuron"], maps: OutputMaps | None = None
) -> TranscoderSet:
    """The `k` largest |value| of each token and layer stay, optionally followed by a trained output map."""
    return neuron_transcoder_set(model, [lambda values: ~dropped_mask(values, k)] * len(all_layers(model)), fill, maps)


def ablation_transcoders(model: Qwen3ForCausalLM, ablation: MeanAblation) -> TranscoderSet:
    """The transcoders of an arm built by `ablation.configured_ablations`, so graphs and KL score the same gate."""
    if isinstance(ablation, TopKAblation):
        return top_k_transcoders(model, ablation.k, ablation.poles.replacement, ablation.maps)
    return band_transcoders(model, ablation.poles)


def all_layers(model: Qwen3ForCausalLM) -> range:
    return range(model.config.num_hidden_layers)


def neuron_transcoder_set(
    model: Qwen3ForCausalLM, rules: list[KeepRule], fill: Float[Tensor, "layer neuron"], maps: OutputMaps | None = None
) -> TranscoderSet:
    dtype = model.dtype
    layers = {}
    for layer in all_layers(model):
        correction = () if maps is None else (maps.weight[layer].detach().to(dtype), maps.bias[layer].detach().to(dtype))
        layers[layer] = NeuronTranscoder(model.model.layers[layer].mlp, rules[layer], fill[layer].to(dtype), *correction)
    return TranscoderSet(layers, feature_input_hook="mlp.hook_in", feature_output_hook="mlp.hook_out")


def replacement_model(
    model: Qwen3ForCausalLM, tokenizer: PreTrainedTokenizerBase, transcoders: TranscoderSet
) -> NNSightReplacementModel:
    """Wraps an already loaded model, as `NNSightReplacementModel.from_config` does, so that arms can share its weights.

    The device is passed on because the wrapper otherwise moves the model to the default accelerator.
    """
    model.use_kernels = False  # fused norm kernels, on by default on CUDA, hide the norm scale the library freezes
    model.set_attn_implementation("eager")  # the library freezes the patterns inside the eager attention
    wrapped = NNSightReplacementModel(model, tokenizer=tokenizer, task="text-generation", dispatch=True, device=model.device)
    wrapped._configure_replacement_model(transcoders)
    return wrapped


class GraphScore(BaseModel):
    replacement: float
    completeness: float
    nodes: int
    active: int
    """Kept neurons before the node limit."""


def limited_graph(
    model: Qwen3ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    transcoders: TranscoderSet,
    tokens: Int[Tensor, " token"],
    max_nodes: int,
    batch_size: int,
) -> tuple[Graph, int]:
    """The graph of the `max_nodes` most influential nodes, with all other kept neurons counted as error.

    Also returns the number of kept neurons before the limit.
    """
    ranked = attribute(tokens, replacement_model(model, tokenizer, transcoders), max_feature_nodes=max_nodes, batch_size=batch_size)
    active = len(ranked.active_features)
    if active <= max_nodes:
        return ranked, active
    limited = LimitedTranscoders(transcoders, ranked.active_features[ranked.selected_features])
    return attribute(tokens, replacement_model(model, tokenizer, limited), batch_size=batch_size), active


def graph_score(graph: Graph, active: int) -> GraphScore:
    replacement, completeness = compute_graph_scores(graph)
    return GraphScore(replacement=replacement, completeness=completeness, nodes=len(graph.selected_features), active=active)


def full_graph_score(
    model: Qwen3ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    transcoders: TranscoderSet,
    tokens: Int[Tensor, " token"],
    batch_size: int,
) -> GraphScore:
    """`graph_score` of the graph with every kept neuron, without storing its edges."""
    return full_graph_credit(model, tokenizer, transcoders, tokens, batch_size)[0]


def full_graph_credit(
    model: Qwen3ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    transcoders: TranscoderSet,
    tokens: Int[Tensor, " token"],
    batch_size: int,
    attribution_targets: Int[Tensor, " target"] | None = None,
    verbose: bool = False,
) -> tuple[GraphScore, Int[Tensor, "node 3"], Float[Tensor, " node"]]:
    """The score, every kept neuron as (layer, token, neuron), and the library's influence of each on the output.

    - `circuit-tracer` stores a node x node matrix, about 44 GB for the 105,000 nodes of a 12-token prompt.
    - Edges only run from earlier to later layers. Going from the last layer to the first, a node's credit is final before
      it is passed on, so each batch of edges is needed once.
    - The edges and the normalization are the library's: a node splits its credit over its inputs by |edge|.
    - `attribution_targets`: token ids of the logits to explain. None: the library's default, the most likely logits.
    """
    wrapped = replacement_model(model, tokenizer, transcoders)
    context, targets = attribution_context(wrapped, tokens, batch_size, attribution_targets)
    layer_of, token_of, _ = context.activation_matrix.indices()
    n_layers, n_tokens, _ = context.activation_matrix.shape
    n_neurons = len(layer_of)
    errors = slice(n_neurons, n_neurons + n_layers * n_tokens)
    words = slice(errors.stop, errors.stop + n_tokens)

    credit = torch.zeros(words.stop, device=layer_of.device)
    probabilities = targets.logit_probabilities.to(credit)

    def pass_back(layers: Tensor, positions: Tensor, reads: Tensor, held: Tensor) -> None:
        """Each target hands the credit it holds to the nodes that feed it."""
        credit.add_(held @ normalize_matrix(context.compute_batch(layers, positions, reads).to(credit)))

    for start in range(0, len(targets), batch_size):
        reads = targets.logit_vectors[start : start + batch_size]
        at_output = torch.full((len(reads),), n_layers, device=credit.device)
        last_token = torch.full((len(reads),), n_tokens - 1, device=credit.device)
        pass_back(at_output, last_token, reads, probabilities[start : start + batch_size])
    started = time.time()
    for layer in reversed(range(n_layers)):
        for batch in (layer_of == layer).nonzero()[:, 0].split(batch_size):
            pass_back(layer_of[batch], token_of[batch], context.encoder_vecs[batch], credit[batch])
        if verbose:
            print(f"[credit] layer {layer} done, {int((layer_of >= layer).sum()):,} of {n_neurons:,} nodes, "
                  f"{time.time() - started:.0f} s", flush=True)

    on_words, on_errors = credit[words].sum(), credit[errors].sum()
    score = GraphScore(
        replacement=float(on_words / (on_words + on_errors)),
        # As in the library, the error and word nodes themselves count as fully explained targets.
        completeness=float(1 - on_errors / (credit.sum() + probabilities.sum())),
        nodes=n_neurons,
        active=n_neurons,
    )
    return score, context.activation_matrix.indices().T, credit[:n_neurons]


def attribution_context(
    wrapped: NNSightReplacementModel,
    tokens: Int[Tensor, " token"],
    batch_size: int,
    attribution_targets: Int[Tensor, " target"] | None = None,
) -> tuple[AttributionContext, AttributionTargets]:
    """Phases 0 to 2 of `circuit_tracer.attribute`: everything needed to ask for edges. None: the default targets."""
    input_ids = wrapped.ensure_tokenized(tokens)
    context = wrapped.setup_attribution(input_ids)
    with wrapped.trace() as tracer:
        with tracer.invoke(input_ids.expand(batch_size, -1)):
            pass
        barrier = tracer.barrier(2)
        wrapped.configure_gradient_flow(tracer)
        wrapped.configure_skip_connection(tracer, barrier=barrier)
        context.cache_residual(wrapped, tracer, barrier=barrier)
    targets = AttributionTargets(
        attribution_targets=attribution_targets, logits=context.logits[0, -1], unembed_proj=wrapped.unembed_weight, tokenizer=wrapped.tokenizer
    )
    return context, targets
