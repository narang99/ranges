"""Public per-layer transcoders in place of the MLPs, with no error added back."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import PreTrainedModel

from .config import TranscoderArm
from .models import hooks

Residual = Float[Tensor, "batch seq d_model"]


class Transcoder:
    """One layer: ReLU(W_enc x + b_enc) W_dec + b_dec, computed in float32 as `circuit-tracer` does.

    Weights keep the bfloat16 of the files, and the decoder stays in CPU memory. Only the decoder rows of active features
    move to the GPU. All 28 layers then fit on a 24 GB card beside the model.
    """

    def __init__(self, weights: dict[str, Tensor], device: torch.device | str):
        expected = {"W_enc", "W_dec", "b_enc", "b_dec"}
        if set(weights) != expected:  # a threshold or a skip matrix would need another formula
            raise ValueError(f"Expected a plain ReLU transcoder with {expected}, found {set(weights)}")
        self.encoder = weights["W_enc"].to(device)
        self.encoder_bias = weights["b_enc"].to(device).float()
        self.decoder = weights["W_dec"].cpu()
        self.decoder_bias = weights["b_dec"].to(device).float()
        self.learned_numbers = sum(tensor.numel() for tensor in weights.values())

    def encode(self, inputs: Residual) -> Float[Tensor, "batch seq feature"]:
        return F.linear(inputs.float(), self.encoder.float(), self.encoder_bias).relu_()

    def decode(self, features: Float[Tensor, "batch seq feature"]) -> Residual:
        used = features.flatten(0, 1).any(0).nonzero()[:, 0]
        rows = self.decoder[used.cpu()].to(features.device).float()
        return features[..., used] @ rows + self.decoder_bias


def load_transcoders(repo: str, revision: str, layers: int, device: torch.device | str) -> list[Transcoder]:
    folder = Path(snapshot_download(repo, revision=revision, allow_patterns=["layer_*.safetensors"]))
    return [Transcoder(load_file(folder / f"layer_{layer}.safetensors"), device) for layer in range(layers)]


class TranscoderReplacement:
    """Every MLP output replaced by its transcoder's. `active` collects the number of active features per real token."""

    def __init__(self, transcoders: list[Transcoder], add_error: bool = False, keep_first_token: bool = False, chunk: int = 1024):
        self.transcoders = transcoders
        self.add_error = add_error
        """Only for checking the wiring: with the error added, the model must equal the intact one."""
        self.keep_first_token = keep_first_token
        """The first token has an outlier norm that switches on tens of thousands of features."""
        self.chunk = chunk
        """Tokens encoded at once. One token has 163,840 features, so a batch of long prompts does not fit."""
        self.tokens: Bool[Tensor, "batch seq"] | None = None
        self.active: list[list[Tensor]] = [[] for _ in transcoders]
        self.first: Int[Tensor, " batch"] | None = None

    def find_first_token(self, _module: nn.Module, _args: tuple, kwargs: dict) -> None:
        """Before each forward pass: the column of each row's first real token. None in the later steps of a generation."""
        cache = kwargs.get("cache", kwargs.get("past_key_values"))  # transformers renamed it during version 5
        started = cache is not None and cache.get_seq_length() > 0
        if not self.keep_first_token or started:
            self.first = None
            return
        ids, mask = kwargs["input_ids"], kwargs.get("attention_mask")
        self.first = ids.new_zeros(len(ids)) if mask is None else mask.long().argmax(1)

    def replace(self, layer: int):
        def hook(_module: nn.Module, args: tuple[Tensor, ...], output: Residual) -> Residual:
            transcoder = self.transcoders[layer]
            written, active = [], []
            for inputs in args[0].flatten(0, 1).split(self.chunk):
                features = transcoder.encode(inputs[None])
                active.append((features > 0).sum(-1)[0])
                written.append(transcoder.decode(features)[0])
            if self.tokens is not None:
                self.active[layer].append(torch.cat(active).view(output.shape[:2])[self.tokens].cpu())
            replaced = torch.cat(written).view_as(output).to(output.dtype)
            if self.add_error:
                replaced = replaced + (output - replaced)
            if self.first is not None:
                rows = torch.arange(len(output), device=output.device)
                replaced[rows, self.first] = output[rows, self.first]
            return replaced

        return hook

    @contextmanager
    def applied(self, model: PreTrainedModel, _adapter: object = None) -> Iterator[None]:
        handles = [block.mlp.register_forward_hook(self.replace(layer)) for layer, block in enumerate(model.model.layers)]
        with hooks([model.register_forward_pre_hook(self.find_first_token, with_kwargs=True), *handles]):
            yield


def load_replacement(arm: TranscoderArm, model: PreTrainedModel) -> TranscoderReplacement:
    transcoders = load_transcoders(arm.repo, arm.revision, model.config.num_hidden_layers, model.device)
    return TranscoderReplacement(transcoders, keep_first_token=arm.keep_first_token)
