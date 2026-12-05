"""Collect writer activation quantiles at real token positions."""

import torch
from jaxtyping import Float, Int
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import batches
from .config import TextSample, Writer
from .corpus import corpus_windows
from .models import ModelAdapter, hooks

NEURON_CHUNK = 256
"""Neurons sorted at once on the GPU; 512 warned of memory on an L4."""


def collect_windows(cfg: TextSample, tokenizer: PreTrainedTokenizerBase) -> list[list[int]]:
    windows = []
    for corpus in cfg.corpora:
        start = len(windows)
        windows += [w for _, w in corpus_windows(corpus, tokenizer, cfg.window, cfg.min_window, cfg.seed)]
        print(f"[corpus] {corpus.name}: {len(windows) - start} windows, {sum(len(w) for w in windows[start:])} tokens")
    if not windows:
        raise ValueError("No corpus windows matched the sampling settings")
    return windows


class StopForward(Exception):
    """The projection hook has captured the activations it needs."""


def read_neurons(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    layer: int,
    input_ids: Int[Tensor, "batch seq"],
    attention_mask: Int[Tensor, "batch seq"],
    writer: Writer = "mlp",
) -> Float[Tensor, "batch seq neuron"]:
    acts: dict[str, Tensor] = {}

    def store_and_stop(_module, args) -> None:
        acts["a"] = args[0].detach()
        raise StopForward

    handle = adapter.writer_projection(model, layer, writer).register_forward_pre_hook(store_and_stop)
    with hooks([handle]):
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except StopForward:
            return acts["a"]
    raise RuntimeError(f"{writer} projection did not run at layer {layer}")


@torch.no_grad()
def layer_activations(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    windows: list[list[int]],
    cfg: TextSample,
    layer: int,
    pad_id: int,
    writer: Writer = "mlp",
) -> Float[Tensor, "token neuron"]:
    """All units of one layer at every kept token, in fp16 on the CPU (210k x 12288 is about 5 GB)."""
    rows = []
    for batch in batches(windows, pad_id, cfg.batch_size, model.device):
        a = read_neurons(model, adapter, layer, batch.input_ids, batch.attention_mask, writer)
        keep = batch.attention_mask.bool().to(a.device)
        keep[:, : cfg.skip_first] = False
        rows.append(a[keep].half().cpu())
    return torch.cat(rows)


def quantiles_per_neuron(
    acts: Float[Tensor, "token neuron"], quantiles: list[float], device: str | torch.device = "cpu"
) -> Float[Tensor, "quantile neuron"]:
    """The k-th smallest value per neuron, k = int(q * n_tokens), sorted in chunks of neurons."""
    ranks = torch.tensor([max(1, int(q * len(acts))) - 1 for q in quantiles], device=device)
    out = torch.empty(len(quantiles), acts.shape[1])
    for c in range(0, acts.shape[1], NEURON_CHUNK):
        chunk = acts[:, c : c + NEURON_CHUNK].to(device).float()
        out[:, c : c + NEURON_CHUNK] = chunk.sort(0).values[ranks].cpu()
    return out
