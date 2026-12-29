"""The baselines: the plans and options on the CPU, and the kernels against the plain PyTorch rules of the papers on a
GPU."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from rolm import baselines, reuse
from rolm.baselines import kernels, reference
from rolm.config import Step
from rolm.reuse import PagedCache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def gpu(test):
    return pytest.mark.gpu(needs_cuda(test))

HEADS, DIM, BLOCK, LOOPS = 8, 64, 16, 12
LENGTHS = [3801, 2049, 512, 33, 5]
TOLERANCE = 0.02  # relative error of the output; the kernels read bf16 and the references fp32


def build(name: str, options: dict, loops: int = 32):
    return reuse.from_config(SimpleNamespace(**{name: options}), loops)


# ---------------------------------------------------------------- CPU


def test_the_model_options_select_one_method():
    assert isinstance(build("wise", {}), baselines.Wise)
    assert isinstance(build("rolm", {}), reuse.Reuse)
    assert reuse.from_config(SimpleNamespace(), 32) is None
    with pytest.raises(ValueError, match="choose one method"):
        reuse.from_config(SimpleNamespace(wise={}, rolm={}), 32)


def test_published_plans_for_huginn():
    assert build("wise", {}).plan == (Step.EXACT,) * 11 + (Step.READ,) + (Step.ROUTE,) * 20
    assert build("flashloop", {}).plan == (Step.EXACT,) * 3 + (Step.READ,) + (Step.ROUTE,) * 28
    assert build("streaming", {}).plan == (Step.EXACT,) * 4 + (Step.ROUTE,) * 28


def test_published_options_are_the_defaults():
    assert baselines.WiseOptions() == baselines.WiseOptions(full_loops=12, mass=0.95)
    assert baselines.FlashLoopOptions() == baselines.FlashLoopOptions(full_loops=4, first=0.76, last=0.10)
    assert baselines.StreamingOptions() == baselines.StreamingOptions(full_loops=4, sinks=4, window=255)


def test_options_can_change_and_wrong_ones_are_refused():
    assert build("wise", {"full_loops": 6}).plan.count(Step.EXACT) == 5
    wrong = (("wise", {"masss": 0.9}), ("flashloop", {"first": 1.5}), ("streaming", {"window": -1}), ("wise", {"full_loops": 40}))
    for name, options in wrong:
        with pytest.raises(ValueError):
            build(name, options)


def test_a_source_loop_that_nobody_follows_is_exact_attention():
    assert build("wise", {"full_loops": 32}).plan == (Step.EXACT,) * 32


def test_flashloop_share_decays_linearly_from_first_to_last():
    method = build("flashloop", {})
    shares = method._fractions[4:]
    assert shares[0] == 0.76 and shares[-1] == pytest.approx(0.10)
    steps = [a - b for a, b in zip(shares, shares[1:])]
    assert max(steps) - min(steps) < 1e-12 and min(steps) > 0
    assert set(build("flashloop", {"first": 0.2, "last": 0.2})._fractions[4:]) == {0.2}


def test_the_engine_is_checked_once_with_a_clear_error():
    keys = torch.zeros(4, BLOCK, HEADS, DIM)
    table, lengths = torch.zeros(1, 8, dtype=torch.int32), torch.ones(1, dtype=torch.int32)
    out = torch.zeros(1, HEADS, DIM)
    method = build("streaming", {})
    with pytest.raises(ValueError, match="one query head per key-value head"):
        method.attend("layer", 5, torch.zeros(1, 2 * HEADS, DIM), PagedCache(keys, keys, table, lengths, 0.125), out)
    long_table = torch.zeros(1, 4096 // BLOCK + 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="up to 4096 tokens"):
        method.attend("layer", 5, torch.zeros(1, HEADS, DIM), PagedCache(keys, keys, long_table, lengths, 0.125), out)


def test_exact_loops_are_not_the_business_of_the_method():
    keys = torch.zeros(4, BLOCK, HEADS, DIM)
    cache = PagedCache(keys, keys, torch.zeros(1, 8, dtype=torch.int32), torch.ones(1, dtype=torch.int32), 0.125)
    with pytest.raises(ValueError, match="exact attention"):
        build("wise", {}).attend("layer", 0, torch.zeros(1, HEADS, DIM), cache, torch.zeros(1, HEADS, DIM))


def test_reference_wise_support_holds_the_mass_with_the_fewest_chunks():
    weights = torch.zeros(1, 1, 128)
    weights[..., 0:32] = 0.5 / 32
    weights[..., 64:96] = 0.3 / 32
    weights[..., 32:64] = 0.2 / 32
    keep = reference.wise_support(weights, torch.tensor([128]), 0.75)
    assert keep[0, 0].tolist() == [True] * 32 + [False] * 32 + [True] * 32 + [False] * 32
    assert reference.wise_support(weights, torch.tensor([128]), 1.0)[0, 0].tolist() == [True] * 96 + [False] * 32


# ---------------------------------------------------------------- GPU


class Paged:
    """A random key-value cache twice: dense for the reference, paged in shuffled blocks for the kernels. The last token
    of every request is replaced by a new key and value at every loop, as it is when a looped model runs its loops."""

    def __init__(self, lengths: list[int], peak: float, seed: int = 0) -> None:
        generator = torch.Generator("cuda").manual_seed(seed)
        self.lengths = lengths
        requests, blocks = len(lengths), (max(lengths) + BLOCK - 1) // BLOCK
        self.positions = blocks * BLOCK
        random = lambda *shape: torch.randn(*shape, device="cuda", generator=generator)
        self.base = random(requests, HEADS, DIM)
        spread = random(requests, self.positions, HEADS, 1).abs() * peak
        self.k = (random(requests, self.positions, HEADS, DIM) * 1.2 + self.base[:, None] * spread).bfloat16()
        self.v = random(requests, self.positions, HEADS, DIM).bfloat16()
        table = torch.randperm(requests * blocks + 8, device="cuda", generator=generator)[: requests * blocks].view(requests, blocks)
        pool = torch.zeros(requests * blocks + 8, BLOCK, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        self.keys, self.values = pool.clone(), pool.clone()
        self.keys[table.flatten()] = self.k.view(requests * blocks, BLOCK, HEADS, DIM)
        self.values[table.flatten()] = self.v.view(requests * blocks, BLOCK, HEADS, DIM)
        self.table = table.to(torch.int32)
        self.length = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        self.cache = PagedCache(self.keys, self.values, self.table, self.length, 1 / math.sqrt(DIM))
        self.random = random

    def change_own_token(self) -> None:
        for r, length in enumerate(self.lengths):
            key, value = (self.random(HEADS, DIM).bfloat16() for _ in range(2))
            block, offset = int(self.table[r, (length - 1) // BLOCK]), (length - 1) % BLOCK
            self.keys[block, offset], self.values[block, offset] = key, value
            self.k[r, length - 1], self.v[r, length - 1] = key, value

    def query(self, loop: int) -> torch.Tensor:
        """A query that drifts away from the one of the source loop."""
        generator = torch.Generator("cuda").manual_seed(1)
        start = self.base * 0.6 + torch.randn(self.base.shape, device="cuda", generator=generator) * 0.8
        drift = torch.randn(self.base.shape, device="cuda", generator=generator)
        return (start + drift * 0.05 * (loop + 1) ** 0.7).bfloat16()


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def run(name: str, options: dict, lengths: list[int], peak: float = 0.5, loops: int = LOOPS):
    """Yields (loop, kernel output, reference output, keys read by the kernel, keys read by the reference) for every
    loop that the method serves."""
    method = build(name, options, loops)
    data = Paged(lengths, peak)
    length = data.length.long()
    state = None
    for loop, step in enumerate(method.plan):
        if step is Step.EXACT:
            continue
        data.change_own_token()
        q = data.query(loop)
        out = torch.zeros(len(lengths), HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        method.attend("layer", loop, q, data.cache, out)
        sink = method._state.get("layer")
        if name == "wise":
            if step is Step.READ:
                expected, weights = reference.attend(q, data.k, data.v, length)
                keep = reference.wise_support(weights, length, method.options.mass)
            else:
                expected, _ = reference.attend(q, data.k, data.v, length, keep)
            count = sink.count.long()
            first = sink.chunks.long()
            chunk_ok = torch.arange(kernels.CHUNKS, device="cuda")[None, None] < count[..., None]
            size = (torch.minimum(first * kernels.CHUNK + kernels.CHUNK, length[:, None, None]) - first * kernels.CHUNK).clamp_min(0)
            read = float((size * chunk_ok).sum())
            wanted = float(keep.expand(-1, HEADS, -1).sum())
        elif name == "flashloop":
            if step is Step.READ:
                expected, ref_state = reference.flashloop_read(q, data.k, data.v, length)
                read = wanted = float(length.sum()) * HEADS
            else:
                expected, ref_state = reference.flashloop_route(q, data.k, data.v, length, ref_state, method._fractions[loop])
                read, wanted = float(sink.count.sum()), float(ref_state.keys.sum())
        else:
            keep = reference.streaming_keep(length, data.positions, method.options.sinks, method.options.window)
            expected, _ = reference.attend(q, data.k, data.v, length, keep)
            read = wanted = float(keep.sum()) * HEADS
        yield loop, out, expected, read, wanted, data, q


@pytest.mark.parametrize("name,options,peak", [
    ("wise", {"full_loops": 4}, 0.5),
    ("wise", {"full_loops": 4}, 1.2),
    ("wise", {"full_loops": 4, "mass": 1.0}, 0.5),
    ("flashloop", {}, 0.5),
    ("flashloop", {}, 1.2),
    ("flashloop", {"first": 0.2, "last": 0.2}, 0.5),
    ("flashloop", {"first": 1.0, "last": 1.0}, 0.5),
    ("streaming", {}, 0.5),
    ("streaming", {"sinks": 2, "window": 100}, 0.5),
])
@pytest.mark.parametrize("lengths", [LENGTHS, [4090, 1000, 64, 1]])
@gpu
def test_kernels_follow_the_published_rule_loop_by_loop(name, options, peak, lengths):
    steps = 0
    for loop, out, expected, read, wanted, _, _ in run(name, options, lengths, peak):
        assert relative_error(out, expected) < TOLERANCE, f"loop {loop}"
        assert abs(read - wanted) <= 5e-4 * sum(lengths) * HEADS, f"loop {loop}: read {read} keys, the rule reads {wanted}"
        steps += 1
    assert steps > 1


@pytest.mark.parametrize("name,options", [
    ("wise", {"full_loops": 4, "mass": 1.0}),
    ("flashloop", {"first": 1.0, "last": 1.0}),
    ("streaming", {"sinks": 4096, "window": 4096}),
])
@gpu
def test_reading_everything_equals_exact_attention(name, options):
    for loop, out, _, _, _, data, q in run(name, options, LENGTHS):
        exact, _ = reference.attend(q, data.k, data.v, data.length.long())
        assert relative_error(out, exact) < TOLERANCE, f"loop {loop}"


@gpu
def test_flashloop_reads_the_published_share_of_keys():
    reads = []
    for loop, _, _, read, _, _, _ in run("flashloop", {}, LENGTHS):
        reads.append(read / (sum(LENGTHS) * HEADS))
    assert reads[0] == 1.0
    assert reads[1] == pytest.approx(0.76, abs=2e-3)
    assert reads[-1] < reads[1]


@gpu
def test_state_is_dropped_by_reset_and_layers_do_not_share_it():
    method = build("wise", {"full_loops": 2}, 4)
    data = Paged(LENGTHS, 0.5)
    q = data.query(1)
    out = torch.zeros(len(LENGTHS), HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    method.attend("a", 1, q, data.cache, out)
    assert set(method._state) == {"a"}
    method.reset()
    assert not method._state
    with pytest.raises(KeyError):
        method.attend("a", 2, q, data.cache, out)


@pytest.mark.parametrize("name", ["wise", "flashloop", "streaming"])
@gpu
def test_the_padding_of_a_decode_graph_is_left_alone(name):
    """vLLM pads the batch of a CUDA graph with requests of length 0 whose page numbers are -1. No kernel may read keys for them."""
    alone, padded = build(name, {}), build(name, {})
    data = Paged(LENGTHS, 0.5)
    cache = data.cache
    table = torch.cat([cache.table, torch.full_like(cache.table[:2], -1)])
    lengths = torch.cat([cache.lengths, torch.zeros_like(cache.lengths[:2])])
    with_padding = cache._replace(table=table, lengths=lengths)
    requests = len(LENGTHS)
    for loop, step in enumerate(alone.plan):
        if step is Step.EXACT:
            continue
        q = data.query(loop)
        expected = torch.zeros(requests, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        out = torch.zeros(requests + 2, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        alone.attend("layer", loop, q, cache, expected)
        padded.attend("layer", loop, torch.cat([q, q[:2]]), with_padding, out)
        assert torch.equal(out[:requests], expected), f"loop {loop}"
        if name != "streaming" and not (name == "flashloop" and step is Step.READ):
            assert not padded._state["layer"].count[requests:].any(), f"loop {loop}: keys were picked for an empty request"
