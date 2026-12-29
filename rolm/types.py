"""The tensors that the kernels exchange with a serving engine."""
from __future__ import annotations

from typing import NamedTuple

import torch


class PagedCache(NamedTuple):
    """The key-value cache of one looped layer, shared by all loops, as vLLM pages it.

    The key and the value of the token that is being generated are already in it."""

    keys: torch.Tensor  # [blocks, block_size, kv_heads, dim], any strides but 1 in the last dimension
    values: torch.Tensor  # same layout
    table: torch.Tensor  # [requests, max_blocks] int32: the block of every page of a request
    lengths: torch.Tensor  # [requests] int32: tokens in the cache, the current one included
    scale: float  # 1 / sqrt(dim)


class ChunkState(NamedTuple):
    """What a read stores for every query head."""

    query: torch.Tensor  # [requests, heads, dim]: the query of the read
    outputs: torch.Tensor  # [requests, heads, chunks, dim] fp16
    gradients: torch.Tensor  # [requests, heads, chunks, dim] fp16: gradient of the log-mass with respect to the query
    masses: torch.Tensor  # [requests, heads, chunks] fp32: log-mass, very negative where a chunk holds no key
