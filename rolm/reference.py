"""ROLM in plain PyTorch for one request: Algorithm 1 of the paper, with dense tensors.
The kernels in `rolm.kernels` compute the same thing.

Shapes: `keys` and `values` are [tokens, kv_heads, dim] and include the token being generated, which is the last one.
`query` is [heads, dim].
The distant context is every token from the end of the sinks to the start of the window.
It is cut into chunks of ceil(distant / chunks) tokens. The last chunk may be shorter, and chunks past the end are empty.
All other tokens are the near tokens.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch


class State(NamedTuple):
    query: torch.Tensor  # [heads, dim]: the query of the read
    outputs: torch.Tensor  # [heads, chunks, dim]: attention output over the keys of each chunk
    gradients: torch.Tensor  # [heads, chunks, dim]: gradient of the log-mass with respect to the query
    masses: torch.Tensor  # [heads, chunks]: log of the summed exponential scores of each chunk, -inf where the chunk is empty


def chunk_ranges(tokens: int, sinks: int, window: int, chunks: int) -> list[range]:
    """The token positions of every chunk, counted from the end of the sinks."""
    end = max(tokens - 1 - window, sinks)
    length = max(math.ceil((end - sinks) / chunks), 1)
    return [range(min(sinks + c * length, end), min(sinks + (c + 1) * length, end)) for c in range(chunks)]


def _expand(x: torch.Tensor, heads: int) -> torch.Tensor:
    """[tokens, kv_heads, dim] to [tokens, heads, dim]: a group of query heads shares one key-value head."""
    return x.repeat_interleave(heads // x.shape[1], dim=1)


def read(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, chunks: int, sinks: int = 4, window: int = 60) -> State:
    """One pass over the distant context: output, log-mass and gradient of every chunk at the query of the read."""
    heads, dim = query.shape
    keys, values = _expand(keys, heads), _expand(values, heads)
    outputs, gradients = query.new_zeros(heads, chunks, dim), query.new_zeros(heads, chunks, dim)
    masses = query.new_full((heads, chunks), -math.inf)
    for c, span in enumerate(chunk_ranges(keys.shape[0], sinks, window, chunks)):
        if len(span) == 0:
            continue
        k, v = keys[span.start : span.stop], values[span.start : span.stop]
        scores = torch.einsum("hd,thd->ht", query, k) / math.sqrt(dim)
        weights = scores.softmax(-1)
        outputs[:, c] = torch.einsum("ht,thd->hd", weights, v)
        masses[:, c] = scores.logsumexp(-1)
        gradients[:, c] = torch.einsum("ht,thd->hd", weights, k) / math.sqrt(dim)  # d log-mass / d query
    return State(query, outputs, gradients, masses)


def route(
    query: torch.Tensor, state: State, keys: torch.Tensor, values: torch.Tensor, sinks: int = 4, window: int = 60, top: int = 0
) -> torch.Tensor:
    """Output at a later loop. The log-mass of every chunk moves along its gradient.

    The `top` chunks with the largest log-mass are read again. The stored outputs are mixed with exact attention
    over the near tokens, weighted by the log-masses."""
    heads, chunks = state.masses.shape
    masses = state.masses + torch.einsum("hcd,hd->hc", state.gradients, query - state.query)  # first order: one dot product per chunk
    outputs = state.outputs
    if top > 0:
        again = masses.topk(min(top, chunks), dim=-1).indices
        exact = read(query, keys, values, chunks, sinks, window)
        masses = masses.scatter(1, again, exact.masses.gather(1, again))
        index = again[..., None].expand(-1, -1, query.shape[-1])
        outputs = outputs.scatter(1, index, exact.outputs.gather(1, index))
    near = torch.ones(keys.shape[0], dtype=torch.bool, device=keys.device)
    near[sinks : max(keys.shape[0] - 1 - window, sinks)] = False
    keys, values = _expand(keys[near], heads), _expand(values[near], heads)
    scores = torch.einsum("hd,thd->ht", query, keys) / math.sqrt(query.shape[-1])
    near_output = torch.einsum("ht,thd->hd", scores.softmax(-1), values)
    weights = torch.cat([scores.logsumexp(-1)[:, None], masses], dim=1).softmax(-1)
    return weights[:, :1] * near_output + torch.einsum("hc,hcd->hd", weights[:, 1:], outputs)
