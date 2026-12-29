"""The state that ROLM keeps between the loops of one token, and the interface that a serving engine calls."""
from __future__ import annotations

from collections.abc import Hashable, Mapping
from importlib import import_module
from typing import Any, Protocol

import torch

from rolm.config import ROLM, Step
from rolm.kernels import read, route
from rolm.types import ChunkState, PagedCache

__all__ = ["METHODS", "ChunkState", "LoopAttention", "PagedCache", "Reuse", "from_config"]


class LoopAttention(Protocol):
    """Attention of the looped layers for tokens that are being generated.

    An engine runs its own attention at `Step.EXACT` and calls `attend` in all other loops."""

    plan: tuple[Step, ...]  # one step per loop

    @classmethod
    def create(cls, options: Mapping[str, Any], loops: int) -> LoopAttention:
        """The method for a model that runs `loops` loops, with options as they arrive through vLLM's `hf_overrides`."""

    def reset(self) -> None:
        """Forgets everything. Engines call it at the start of a forward pass."""

    def attend(self, layer: Hashable, loop: int, query: torch.Tensor, cache: PagedCache, out: torch.Tensor) -> None:
        """Writes the attention output of one layer at one loop (counted from 0) to `out`.

        `query` and `out` are [requests, heads, dim]."""


class Reuse:
    """ROLM as a `LoopAttention`."""

    def __init__(self, config: ROLM, loops: int) -> None:
        self.config = config
        self.plan = config.plan(loops)
        self._state: dict[Hashable, ChunkState] = {}

    @classmethod
    def create(cls, options: Mapping[str, Any], loops: int) -> Reuse:
        return cls(ROLM.parse(options), loops)

    def reset(self) -> None:
        self._state = {}

    def attend(self, layer: Hashable, loop: int, query: torch.Tensor, cache: PagedCache, out: torch.Tensor) -> None:
        step = self.plan[loop]
        if step is Step.READ:
            state = read(query, cache, self.config)
            if self.config.frozen:
                state.gradients.zero_()
            self._state[layer] = state
        route(query, cache, self._state[layer], self.config, out, top=self.config.top if step is Step.ROUTE else 0)


# name of the option in `hf_overrides` -> the class that implements the method, imported when it is asked for
METHODS = {
    "rolm": "rolm.reuse:Reuse",
    "wise": "rolm.baselines:Wise",
    "flashloop": "rolm.baselines:FlashLoop",
    "streaming": "rolm.baselines:Streaming",
}


def from_config(config: Any, loops: int) -> LoopAttention | None:
    """The method that the model options ask for, or None for exact attention."""
    chosen = [name for name in METHODS if getattr(config, name, None) is not None]
    if not chosen:
        return None
    if len(chosen) > 1:
        raise ValueError(f"choose one method, got {chosen}")
    name, options = chosen[0], getattr(config, chosen[0])
    if not isinstance(options, Mapping):
        raise ValueError(f"{name} takes an object with settings, {{}} for the defaults, got {options!r}")
    module, method = METHODS[name].split(":")
    return getattr(import_module(module), method).create(options, loops)
