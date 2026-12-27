"""Record a Qwen3 model's softmax attention weights, or patch chosen layers with weights recorded from another run.

- Patching replaces the weights of every head in a layer. Values still come from the running model.
- A patch is chosen per batch row and per layer, so one batch can hold many arms: row 0 unpatched, row 1 patched in
  layer 0 only, row 2 in every layer, and so on.
- Needs `model.set_attn_implementation("eager")`, the only implementation that computes the weights explicitly.
- Works by replacing `eager_attention_forward` in the Qwen3 modelling module while `installed()` is open.
  Qwen3 looks the function up at call time, so the replacement takes effect without touching the model.
  The replacement is the same maths with grouped heads; it matches the original to float rounding, not bit for bit.
- `PreallocatedLayer` caches keys and values in fixed buffers. Long generations then append in place instead of
  copying the whole cache at every step, which dominated the step time at batch 8 with 1,400-token prompts.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3
from jaxtyping import Bool, Float
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import Cache, DynamicLayer

AttentionWeights = Float[Tensor, "batch head query key"]


class AttentionPatterns:
    """Holds the record and patch state that the replaced attention function reads."""

    def __init__(self):
        self.recorded: dict[int, AttentionWeights] | None = None
        self.record_device: str | None = None
        self.record_layers: set[int] | None = None
        self.donor: dict[int, AttentionWeights] | None = None
        self.patched_rows: dict[int, Bool[Tensor, " batch"] | Bool[Tensor, "batch head"]] | None = None

    def attention(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        """Eager attention with the query heads grouped by key head, so keys and values are never copied per head.

        Same maths as `eager_attention_forward`; `repeat_kv` would copy every cached key and value twice per step.
        """
        batch, query_heads, queries, head_dim = query.shape
        key_heads, keys = key.shape[1], key.shape[2]
        grouped = query.reshape(batch, key_heads, query_heads // key_heads * queries, head_dim)
        scores = (grouped @ key.transpose(2, 3) * scaling).view(batch, query_heads, queries, keys)
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        layer = module.layer_idx
        if self.recorded is not None and (self.record_layers is None or layer in self.record_layers):
            self.recorded[layer] = weights if self.record_device is None else weights.to(self.record_device)
        if self.patched_rows is not None and layer in self.patched_rows:
            rows = self.patched_rows[layer].to(weights.device)
            rows = rows[:, None] if rows.dim() == 1 else rows  # (batch,) patches every head; (batch, head) chosen heads
            # Donor weights may have batch size 1 (one recorded prompt shared by every row); `where` broadcasts it.
            weights = torch.where(rows[:, :, None, None], self.donor[layer].to(weights.device, weights.dtype), weights)
        output = (weights.reshape(batch, key_heads, -1, keys) @ value).view(batch, query_heads, queries, head_dim)
        return output.transpose(1, 2).contiguous(), weights

    @contextmanager
    def installed(self) -> Iterator["AttentionPatterns"]:
        original = qwen3.eager_attention_forward
        qwen3.eager_attention_forward = self.attention
        try:
            yield self
        finally:
            qwen3.eager_attention_forward = original

    @contextmanager
    def record(self, device: str | None = None, layers: set[int] | None = None) -> Iterator[dict[int, AttentionWeights]]:
        """Yields a dict that fills with every layer's weights during the forward passes inside the block.

        `device="cpu"` keeps long prompts' weights (28 layers x 16 heads x 1,400^2 floats is 3.5 GB) off the GPU.
        A patch moves each layer back when it is used. `layers` keeps only those layers.
        """
        self.recorded, self.record_device, self.record_layers = {}, device, layers
        try:
            yield self.recorded
        finally:
            self.recorded, self.record_device, self.record_layers = None, None, None

    @contextmanager
    def patch(self, donor: dict[int, AttentionWeights], patched_rows: dict[int, Tensor]) -> Iterator[None]:
        """In each layer named in `patched_rows`, the rows marked True take the donor's weights for that layer.

        A mask of shape (batch,) patches every head of a marked row; (batch, head) patches only the marked heads.
        """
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


class PreallocatedLayer(DynamicLayer):
    """A dynamic cache layer whose keys and values are views into buffers allocated once, `capacity` tokens long."""

    def __init__(self, key_buffer: Tensor, value_buffer: Tensor):
        super().__init__()
        self.key_buffer, self.value_buffer = key_buffer, value_buffer
        self.device = key_buffer.device
        self.is_initialized = True
        self.set_length(0)

    def set_length(self, length: int) -> None:
        self.length = length
        self.keys = self.key_buffer[:, :, :length]
        self.values = self.value_buffer[:, :, :length]

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs) -> tuple[Tensor, Tensor]:
        end = self.length + key_states.shape[-2]
        assert end <= self.key_buffer.shape[-2], "cache capacity exceeded"
        self.key_buffer[:, :, self.length : end] = key_states
        self.value_buffer[:, :, self.length : end] = value_states
        self.set_length(end)
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self.length


def head_masks(
    patched_heads: list[dict[int, tuple[int, ...] | None]], num_layers: int, num_heads: int, device: str | torch.device = "cpu"
) -> dict[int, Bool[Tensor, "batch head"]]:
    """`patched_heads[r]` maps each layer patched in row r to its patched heads, or to None for every head."""
    masks = torch.zeros(num_layers, len(patched_heads), num_heads, dtype=torch.bool)
    for row, layers in enumerate(patched_heads):
        for layer, heads in layers.items():
            masks[layer, row, slice(None) if heads is None else list(heads)] = True
    return {layer: masks[layer].to(device) for layer in range(num_layers) if masks[layer].any()}


def preallocated_cache(source: DynamicCache, rows: int, capacity: int) -> Cache:
    """An empty cache for `rows` rows, shaped like `source` (any batch size), that can hold `capacity` tokens."""
    layers = []
    for layer in source.layers:
        _, heads, _, head_dim = layer.keys.shape
        shape = (rows, heads, capacity, head_dim)
        layers.append(PreallocatedLayer(layer.keys.new_zeros(shape), layer.values.new_zeros(shape)))
    return Cache(layers=layers)


def copy_prompt(target: Cache, rows: slice | int, source: DynamicCache) -> None:
    """Writes `source`'s cached prompt into `rows` of `target`; a one-row source fills every selected row.

    Every row of a target must hold the same number of tokens, so all rows should get prompts of one length.
    """
    for into, layer in zip(target.layers, source.layers):
        length = layer.keys.shape[-2]
        into.key_buffer[rows, :, :length] = layer.keys if isinstance(rows, slice) else layer.keys[0]
        into.value_buffer[rows, :, :length] = layer.values if isinstance(rows, slice) else layer.values[0]
        into.set_length(length)
