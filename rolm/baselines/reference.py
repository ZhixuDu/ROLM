"""The published rules of the baselines in plain PyTorch on dense tensors, written from the equations of the papers.

The kernels in `rolm.baselines.kernels` are tested against these functions. Nothing here is fast.

Shapes: q [requests, heads, dim]; k and v [requests, positions, heads, dim] with one key-value head per query head;
lengths [requests]. The last position of a request, lengths - 1, is the token that is being generated. A loop is counted
from 1 where a formula needs it.

FlashLoop (arXiv 2609.29812): Eq. 3 is the softmax over the keys of the source loop, Eq. 6 the frozen mass of the picked
keys, Eq. 7 the update of the output. Table 5 gives the settings for Huginn. WISE (arXiv 2609.27373): Eq. 6 to 9 choose
the smallest set of 32-token key chunks that holds a share of the attention mass at the source loop. Later loops attend
to these chunks only.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch


def flashloop_fraction(loop: int, loops: int, full_loops: int, first: float, last: float) -> float:
    """Share of the keys that FlashLoop reads at `loop` (counted from 1, after the full loops). It decays linearly from
    `first` to `last`."""
    start = full_loops + 1
    if loops <= start:
        return first
    return first + (last - first) * (loop - start) / (loops - start)


def _exists(lengths: torch.Tensor, positions: int) -> torch.Tensor:
    """[requests, 1, positions]: True where a key exists."""
    return torch.arange(positions, device=lengths.device)[None, None, :] < lengths[:, None, None]


def logits(q: torch.Tensor, k: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """[requests, heads, positions] in fp32, minus infinity where no key exists."""
    scores = torch.einsum("bhd,bnhd->bhn", q.float(), k.float()) / math.sqrt(q.shape[-1])
    return scores.masked_fill(~_exists(lengths, k.shape[1]), float("-inf"))


def attend(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: torch.Tensor, keep: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Softmax attention over the keys where `keep` is True (default: all). Returns the output [requests, heads, dim]
    and the weights."""
    scores = logits(q, k, lengths)
    if keep is not None:
        scores = scores.masked_fill(~keep, float("-inf"))
    weights = torch.softmax(scores, -1)
    return torch.einsum("bhn,bnhd->bhd", weights, v.float()), weights


def wise_support(weights: torch.Tensor, lengths: torch.Tensor, mass: float, chunk: int = 32) -> torch.Tensor:
    """WISE, Eq. 6 to 9: the smallest set of chunks, highest mass first (ties by position), that holds `mass` of the
    total. Returns [requests, heads, positions] bool, True for the keys of the chosen chunks."""
    requests, heads, positions = weights.shape
    size = (positions + chunk - 1) // chunk
    per_chunk = torch.nn.functional.pad(weights, (0, size * chunk - positions)).view(requests, heads, size, chunk).sum(-1)
    numbers = torch.arange(size, device=weights.device)
    valid = ((lengths + chunk - 1) // chunk)[:, None]
    absent = ~(numbers[None, :] < valid)[:, None, :]
    ranked, order = torch.sort(per_chunk.masked_fill(absent, float("-inf")), dim=-1, descending=True, stable=True)
    count = (ranked.clamp_min(0).cumsum(-1) < mass * per_chunk.sum(-1, keepdim=True)).sum(-1) + 1
    count = torch.minimum(count, valid)
    chosen = torch.zeros_like(per_chunk, dtype=torch.bool).scatter_(-1, order, numbers[None, None, :] < count[..., None])
    return chosen.repeat_interleave(chunk, -1)[..., :positions] & _exists(lengths, positions)


def streaming_keep(lengths: torch.Tensor, positions: int, sinks: int, window: int) -> torch.Tensor:
    """StreamingLLM: the first `sinks` keys, the last `window` keys before the current one, and the current one.
    [requests, 1, positions] bool"""
    index = torch.arange(positions, device=lengths.device)[None, None, :]
    current = (lengths - 1)[:, None, None]
    return ((index < sinks) | (index >= current - window)) & _exists(lengths, positions)


class FlashLoopState(NamedTuple):
    """What FlashLoop carries from one loop to the next."""

    weights: torch.Tensor  # [requests, heads, positions]: the weights of the last loop, zero outside the set
    keys: torch.Tensor  # [requests, heads, positions] bool: the set
    output: torch.Tensor  # [requests, heads, dim]
    own_value: torch.Tensor  # [requests, heads, dim]: the value of the token itself at the last loop


def _own_value(v: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return v[torch.arange(v.shape[0], device=v.device), lengths - 1].float()


def flashloop_read(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, FlashLoopState]:
    """The source loop (dense), Eq. 3."""
    output, weights = attend(q, k, v, lengths)
    return output, FlashLoopState(weights, _exists(lengths, k.shape[1]).expand_as(weights), output, _own_value(v, lengths))


def flashloop_route(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: torch.Tensor, state: FlashLoopState,
                    fraction: float) -> tuple[torch.Tensor, FlashLoopState]:
    """A sparse loop. The set is the top ceil(fraction * keys) keys of the last set by their last weights (Eq. 6). The
    new weights are the frozen mass times a fresh softmax over the set, and the output changes only by what the set
    changes (Eq. 7). The token itself has a new value at every loop, so its old weight is applied to the change of
    its value."""
    budget = torch.ceil(lengths.double() * fraction).long().clamp_min(1)
    top = state.weights.masked_fill(~state.keys, -1.0).topk(int(budget.max()), -1).indices
    rank = torch.arange(top.shape[-1], device=q.device)[None, None, :] < budget[:, None, None]
    keys = torch.zeros_like(state.keys).scatter_(-1, top, rank.expand_as(top)) & state.keys
    frozen = (state.weights * keys).sum(-1, keepdim=True)
    scores = logits(q, k, lengths).masked_fill(~keys, float("-inf"))
    weights = frozen * torch.softmax(scores, -1)
    output = state.output + torch.einsum("bhn,bnhd->bhd", (weights - state.weights) * keys, v.float())
    own = (state.weights * keys).gather(-1, (lengths - 1)[:, None, None].expand_as(frozen))
    value = _own_value(v, lengths)
    output = output + own * (value - state.own_value)
    return output, FlashLoopState(weights, keys, output, value)
