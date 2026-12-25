"""Batches of token ids for the model: chunking, padding, device moves and row order.

- Rows are batched in input order unless the caller passes an `order`.
  - Sorting changes which rows share a batch and how much padding they get, so it is never the default.
- `Batch.index` says where each row sits in the input. `map_rows` uses it to return results in input order.
- A `ReadBatch` also marks the positions whose next-token distribution is read.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Literal, NamedTuple

import torch
from jaxtyping import Bool, Int
from torch import Tensor

TokenIds = Int[Tensor, "batch seq"]
TokenMask = Bool[Tensor, "batch seq"]

Side = Literal["left", "right"]
"""Right padding for reads. Left padding for generation, so every row ends at the last column."""


class Batch(NamedTuple):
    input_ids: TokenIds
    attention_mask: TokenIds
    index: list[int]
    """Where each row sits in the input."""


class ReadBatch(NamedTuple):
    input_ids: TokenIds
    attention_mask: TokenIds
    read: TokenMask
    """Positions whose next-token distribution counts."""

    def next_tokens(self) -> Int[Tensor, " position"]:
        """The real next token at each read position."""
        return self.input_ids.roll(-1, dims=1)[self.read]

    def real_tokens(self) -> TokenMask:
        return self.attention_mask.bool()

    def micro_batches(self, size: int | None) -> list["ReadBatch"]:
        """Groups of at most `size` rows. None: the whole batch."""
        size = size or len(self.input_ids)
        return [ReadBatch(*(t[start : start + size] for t in self)) for start in range(0, len(self.input_ids), size)]


def chunks[T](items: Sequence[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def padded(rows: list[list[int]], pad_id: int, side: Side = "right") -> tuple[TokenIds, TokenIds]:
    """(input_ids, attention_mask), padded to the longest row."""
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        real = slice(width - len(row), width) if side == "left" else slice(0, len(row))
        ids[i, real] = torch.tensor(row)
        mask[i, real] = 1
    return ids, mask


def longest_first(rows: list[list[int]]) -> list[int]:
    """An order that puts rows of similar length in one batch, to waste little padding."""
    return sorted(range(len(rows)), key=lambda i: -len(rows[i]))


def batches(
    rows: list[list[int]],
    pad_id: int,
    batch_size: int,
    device: str | torch.device,
    *,
    side: Side = "right",
    order: list[int] | None = None,
) -> Iterator[Batch]:
    """Padded batches on `device`, taking rows in `order` (input order by default)."""
    order = list(range(len(rows))) if order is None else order
    for index in chunks(order, batch_size):
        ids, mask = padded([rows[i] for i in index], pad_id, side)
        yield Batch(ids.to(device), mask.to(device), index)


def map_rows[T](batched: Iterable[Batch], run: Callable[[Batch], Sequence[T]]) -> list[T]:
    """`run` gives one result per row of a batch. The results come back in input order."""
    results: dict[int, T] = {}
    for batch in batched:
        results.update(zip(batch.index, run(batch), strict=True))
    return [results[i] for i in range(len(results))]


def text_batches(windows: list[list[int]], pad_id: int, batch_size: int, device: str | torch.device) -> Iterator[ReadBatch]:
    """Reads every position that has a real next token."""
    for batch in batches(windows, pad_id, batch_size, device):
        read = torch.zeros_like(batch.attention_mask, dtype=torch.bool)
        read[:, :-1] = batch.attention_mask[:, 1:].bool()
        if read.any():
            yield ReadBatch(batch.input_ids, batch.attention_mask, read)
