"""Settings of ROLM, and what they make every loop of a token do."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any


MAX_SINKS = 16  # the router loads all sinks at once


class Step(Enum):
    """What one loop does with the distant context."""

    EXACT = "exact"  # full attention that keeps nothing, because the next loop reads again
    READ = "read"  # reads all chunks and stores the output, log-mass and gradient of each
    ROUTE = "route"  # updates the weight of every chunk with one dot product and reads the top chunk again


@dataclass(frozen=True)
class ROLM:
    """The defaults are the settings of the paper for every model and benchmark (Dory2.0 reads once: `reads=(1,)`).

    The 64 near tokens of the paper are the 4 sinks and the 60 tokens before the current one. The current token is the
    query's own key and is always read as well."""

    chunks: int = 128  # the distant context is cut into this many chunks; a power of two
    sinks: int = 4  # near tokens at the start of the context, read at every loop
    window: int = 60  # near tokens before the current one, read at every loop together with the token itself
    top: int = 1  # chunks that every routing loop reads again
    reads: tuple[int, ...] | None = None  # loops that read everything, from 1; None: the first, a quarter, and half of the loops
    frozen: bool = False  # control: keep the chunk weights of the read as well ("frozen reuse" in the paper: chunks=1, top=0)

    def __post_init__(self) -> None:
        if self.chunks < 1 or self.chunks & (self.chunks - 1):
            raise ValueError(f"chunks must be a power of two, got {self.chunks}")
        if not 0 <= self.sinks <= MAX_SINKS:
            raise ValueError(f"sinks must lie between 0 and {MAX_SINKS}, got {self.sinks}")
        if self.window < 0:
            raise ValueError(f"window must be at least 0, got {self.window}")
        if not 0 <= self.top <= self.chunks:
            raise ValueError(f"top must lie between 0 and chunks ({self.chunks}), got {self.top}")
        reads = self.reads
        if reads is not None and (not reads or reads[0] != 1 or list(reads) != sorted(set(reads))):
            raise ValueError(f"reads must start with loop 1 and rise, got {self.reads}")

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> ROLM:
        """Settings from JSON-like options, as they arrive through vLLM's `hf_overrides`."""
        known = {f.name for f in fields(cls)}
        if unknown := set(options) - known:
            raise ValueError(f"unknown ROLM settings {sorted(unknown)}; known settings are {sorted(known)}")
        reads = options.get("reads")
        return cls(**{**options, "reads": None if reads is None else tuple(reads)})

    def reads_for(self, loops: int) -> tuple[int, ...]:
        """The loops that read the distant context in a model that runs `loops` loops per token."""
        quarter, half = max(1, (loops + 2) // 4), max(1, loops // 2)
        reads = self.reads or tuple(sorted({1, quarter, half}))
        if reads[-1] > loops:
            raise ValueError(f"reads {reads} do not fit into {loops} loops")
        return reads

    def plan(self, loops: int) -> tuple[Step, ...]:
        """One step per loop. A read that the next loop repeats would store a state that nobody uses, so it is plain
        exact attention."""
        reads = set(self.reads_for(loops))
        steps = []
        for loop in range(1, loops + 1):
            if loop not in reads:
                steps.append(Step.ROUTE)
            elif loop + 1 in reads or loop == loops:
                steps.append(Step.EXACT)
            else:
                steps.append(Step.READ)
        return tuple(steps)
