"""The published methods that the ROLM paper compares with, as `LoopAttention` classes for the same engine: WISE,
FlashLoop and StreamingLLM.

`hf_overrides={"wise": {}}` selects one, and "flashloop" and "streaming" work the same way. The defaults of WISE and
FlashLoop are their published settings for Huginn, those of StreamingLLM the choice of the ROLM paper. The plain PyTorch
rules that the kernels are tested against are in `rolm.baselines.reference`.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import torch

from rolm.baselines import kernels
from rolm.baselines.reference import flashloop_fraction
from rolm.config import Step
from rolm.types import PagedCache

__all__ = ["FlashLoop", "FlashLoopOptions", "Streaming", "StreamingOptions", "Wise", "WiseOptions"]


@dataclass(frozen=True)
class _Options:
    @classmethod
    def parse(cls, options: Mapping[str, Any]):
        """Options from JSON-like data, as they arrive through vLLM's `hf_overrides`."""
        known = {f.name for f in fields(cls)}
        if unknown := set(options) - known:
            raise ValueError(f"unknown {cls.__name__} {sorted(unknown)}; known options are {sorted(known)}")
        return cls(**options)


@dataclass(frozen=True)
class WiseOptions(_Options):
    full_loops: int = 12  # loops of full attention; the last of them chooses the chunks
    mass: float = 0.95  # share of the attention mass that the chosen 32-token chunks hold

    def __post_init__(self) -> None:
        if self.full_loops < 1 or not 0 < self.mass <= 1:
            raise ValueError(f"full_loops must be at least 1 and mass must lie in (0, 1], got {self}")


@dataclass(frozen=True)
class FlashLoopOptions(_Options):
    full_loops: int = 4  # loops of full attention; the last of them is the source loop
    first: float = 0.76  # share of the keys that the first sparse loop reads
    last: float = 0.10  # share at the last loop; the share decays linearly between them, and equal values give a constant share

    def __post_init__(self) -> None:
        if self.full_loops < 1 or not 0 < self.last <= 1 or not 0 < self.first <= 1:
            raise ValueError(f"full_loops must be at least 1 and first and last must lie in (0, 1], got {self}")


@dataclass(frozen=True)
class StreamingOptions(_Options):
    full_loops: int = 4  # loops of full attention
    sinks: int = 4  # first tokens that every later loop reads
    window: int = 255  # tokens before the current one that every later loop reads

    def __post_init__(self) -> None:
        if self.full_loops < 0 or self.sinks < 0 or self.window < 0:
            raise ValueError(f"full_loops, sinks and window must not be negative, got {self}")


def _plan(full_loops: int, loops: int, source: bool) -> tuple[Step, ...]:
    """Full loops, then (if the method has one) a source loop that is the last full loop, then sparse loops."""
    if full_loops > loops:
        raise ValueError(f"{full_loops} full loops do not fit into {loops} loops")
    steps = [Step.EXACT] * full_loops + [Step.ROUTE] * (loops - full_loops)
    if source and full_loops < loops:
        steps[full_loops - 1] = Step.READ
    return tuple(steps)


class _Baseline:
    """What the three methods share: the one-time check of the engine, the state per layer, and the dispatch on the
    step."""

    plan: tuple[Step, ...]

    def __init__(self) -> None:
        self._state: dict[Hashable, Any] = {}
        self._checked = False

    def reset(self) -> None:
        self._state = {}

    def attend(self, layer: Hashable, loop: int, query: torch.Tensor, cache: PagedCache, out: torch.Tensor) -> None:
        if not self._checked:
            _check(query, cache)
            self._checked = True
        step = self.plan[loop]
        if step is Step.READ:
            self._read(layer, query, cache, out, loop)
        elif step is Step.ROUTE:
            self._route(layer, query, cache, out, loop)
        else:
            raise ValueError(f"loop {loop} is exact attention: the engine runs it, not the method")

    def _read(self, layer: Hashable, query: torch.Tensor, cache: PagedCache, out: torch.Tensor, loop: int) -> None:
        raise NotImplementedError

    def _route(self, layer: Hashable, query: torch.Tensor, cache: PagedCache, out: torch.Tensor, loop: int) -> None:
        raise NotImplementedError


def _check(query: torch.Tensor, cache: PagedCache) -> None:
    """The kernels serve one query head per key-value head and contexts up to `kernels.CONTEXT` tokens. Checked once per
    engine start."""
    heads, kv_heads = query.shape[1], cache.keys.shape[2]
    if heads != kv_heads:
        raise ValueError(f"the baseline kernels need one query head per key-value head, got {heads} query and {kv_heads} key-value heads")
    capacity = cache.table.shape[1] * cache.keys.shape[1]
    if capacity > kernels.CONTEXT:
        raise ValueError(f"the baseline kernels serve up to {kernels.CONTEXT} tokens, the engine allows {capacity}: lower max_model_len")
    if query.stride(-1) != 1 or cache.keys.stride(-1) != 1 or cache.values.stride(-1) != 1:
        raise ValueError("the baseline kernels need a last dimension of stride 1 in the query, keys and values")


class Wise(_Baseline):
    """WISE: full attention, then a fixed set of 32-token chunks that holds `mass` of the attention mass at the last
    full loop."""

    def __init__(self, options: WiseOptions, loops: int) -> None:
        super().__init__()
        self.options = options
        self.plan = _plan(options.full_loops, loops, source=True)

    @classmethod
    def create(cls, options: Mapping[str, Any], loops: int) -> Wise:
        return cls(WiseOptions.parse(options), loops)

    def _read(self, layer, query, cache, out, loop) -> None:
        self._state[layer] = kernels.read_wise(query, cache, out, self.options.mass)

    def _route(self, layer, query, cache, out, loop) -> None:
        kernels.route_wise(query, cache, self._state[layer], out)


class FlashLoop(_Baseline):
    """FlashLoop: full attention, then at every loop the top share of the keys of the last loop, by their last weights,
    with the output corrected."""

    def __init__(self, options: FlashLoopOptions, loops: int) -> None:
        super().__init__()
        self.options = options
        self.plan = _plan(options.full_loops, loops, source=True)
        self._fractions = tuple(
            flashloop_fraction(r, loops, options.full_loops, options.first, options.last) if r > options.full_loops else 1.0
            for r in range(1, loops + 1)
        )

    @classmethod
    def create(cls, options: Mapping[str, Any], loops: int) -> FlashLoop:
        return cls(FlashLoopOptions.parse(options), loops)

    def _read(self, layer, query, cache, out, loop) -> None:
        self._state[layer] = kernels.read_flashloop(query, cache, out, kernels.own_value(cache, query.shape[0]))

    def _route(self, layer, query, cache, out, loop) -> None:
        kernels.route_flashloop(query, cache, self._state[layer], self._fractions[loop], out)


class Streaming(_Baseline):
    """StreamingLLM: full attention, then the first `sinks` tokens and the last `window` tokens before the current one."""

    def __init__(self, options: StreamingOptions, loops: int) -> None:
        super().__init__()
        self.options = options
        self.plan = _plan(options.full_loops, loops, source=False)

    @classmethod
    def create(cls, options: Mapping[str, Any], loops: int) -> Streaming:
        return cls(StreamingOptions.parse(options), loops)

    def _route(self, layer, query, cache, out, loop) -> None:
        kernels.route_streaming(query, cache, self.options.sinks, self.options.window, out)
