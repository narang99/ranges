"""Model loading and access to the projection whose input holds the writer activations."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import Qwen3Model, Writer
from .qwen3 import Qwen3Adapter


class ModelAdapter(Protocol):
    def load(self, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]: ...

    def writer_projection(self, model: PreTrainedModel, layer: int, writer: Writer) -> nn.Module: ...


def adapter_for(model: Qwen3Model) -> ModelAdapter:
    return Qwen3Adapter(model)


@contextmanager
def hooks(handles: list[RemovableHandle]) -> Iterator[None]:
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
