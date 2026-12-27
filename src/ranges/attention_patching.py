"""Record a Qwen3 model's softmax attention weights, or patch chosen layers with weights recorded from another run.

- Patching replaces the weights of every head in a layer. Values still come from the running model.
- A patch is chosen per batch row and per layer, so one batch can hold many arms: row 0 unpatched, row 1 patched in
  layer 0 only, row 2 in every layer, and so on.
- Needs `model.set_attn_implementation("eager")`, the only implementation that computes the weights explicitly.
- Works by replacing `eager_attention_forward` in the Qwen3 modelling module while `installed()` is open.
  Qwen3 looks the function up at call time, so the replacement takes effect without touching the model.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3
from jaxtyping import Bool, Float
from torch import Tensor
from transformers import DynamicCache

AttentionWeights = Float[Tensor, "batch head query key"]


class AttentionPatterns:
    """Holds the record and patch state that the replaced attention function reads."""

    def __init__(self):
        self.recorded: dict[int, AttentionWeights] | None = None
        self.donor: dict[int, AttentionWeights] | None = None
        self.patched_rows: dict[int, Bool[Tensor, " batch"]] | None = None

    def attention(self, original, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        output, weights = original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        layer = module.layer_idx
        if self.recorded is not None:
            self.recorded[layer] = weights
        if self.patched_rows is not None and layer in self.patched_rows:
            rows = self.patched_rows[layer].to(weights.device)
            # Donor weights may have batch size 1 (one recorded prompt shared by every row); `where` broadcasts it.
            weights = torch.where(rows[:, None, None, None], self.donor[layer].to(weights.dtype), weights)
            # Same two operations as the original, so a patch with the model's own weights is an exact no-op.
            output = torch.matmul(weights, qwen3.repeat_kv(value, module.num_key_value_groups))
            output = output.transpose(1, 2).contiguous()
        return output, weights

    @contextmanager
    def installed(self) -> Iterator["AttentionPatterns"]:
        original = qwen3.eager_attention_forward

        def attention(*args, **kwargs):
            return self.attention(original, *args, **kwargs)

        qwen3.eager_attention_forward = attention
        try:
            yield self
        finally:
            qwen3.eager_attention_forward = original

    @contextmanager
    def record(self) -> Iterator[dict[int, AttentionWeights]]:
        """Yields a dict that fills with every layer's weights during the forward passes inside the block."""
        self.recorded = {}
        try:
            yield self.recorded
        finally:
            self.recorded = None

    @contextmanager
    def patch(self, donor: dict[int, AttentionWeights], patched_rows: dict[int, Bool[Tensor, " batch"]]) -> Iterator[None]:
        """In each layer named in `patched_rows`, the rows marked True take the donor's weights for that layer."""
        missing = set(patched_rows) - set(donor)
        assert not missing, f"no donor weights for layers {sorted(missing)}"
        self.donor, self.patched_rows = donor, patched_rows
        try:
            yield
        finally:
            self.donor, self.patched_rows = None, None


def rows_by_layer(patched_layers: list[tuple[int, ...]], num_layers: int, device: str | torch.device = "cpu") -> dict[int, Bool[Tensor, " batch"]]:
    """`patched_layers[r]` lists the layers patched in row r. Layers no row patches are left out of the result."""
    rows = torch.zeros(num_layers, len(patched_layers), dtype=torch.bool)
    for row, layers in enumerate(patched_layers):
        rows[list(layers), row] = True
    return {layer: rows[layer].to(device) for layer in range(num_layers) if rows[layer].any()}


def stack_caches(caches: list[DynamicCache]) -> DynamicCache:
    """One cache whose batch rows are the given caches' rows, in order. All must hold the same number of tokens.

    Lets each row's prompt pass run alone at batch size 1, so the prompt never depends on what shares its batch.
    Reuses the first cache's layer objects and overwrites their tensors.
    """
    merged = caches[0]
    for index, layer in enumerate(merged.layers):
        layer.keys = torch.cat([c.layers[index].keys for c in caches])
        layer.values = torch.cat([c.layers[index].values for c in caches])
    return merged
