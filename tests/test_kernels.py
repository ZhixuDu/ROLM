"""The GPU kernels against the plain PyTorch reference, on random paged caches with requests of very different lengths."""
import math

import pytest
import torch

pytest.importorskip("triton")
from rolm import reference
from rolm.config import ROLM
from rolm.kernels import read, route
from rolm.reuse import PagedCache, Reuse

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]

BLOCK_SIZE = 16
# With 66 tokens only one distant token is left, so all chunks but one are empty. With 5 there is no distant token.
LENGTHS = [3800, 1700, 300, 70, 66, 5]
SHAPES = [(55, 55, 96), (32, 8, 64), (24, 8, 128)]  # heads, key-value heads, dim


def paged_cache(lengths, kv_heads, dim):
    pages = [math.ceil(n / BLOCK_SIZE) for n in lengths]
    keys = torch.randn(sum(pages) + 1, BLOCK_SIZE, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    table = torch.zeros(len(lengths), max(pages), dtype=torch.int32, device="cuda")
    order = torch.randperm(sum(pages), device="cuda") + 1  # request pages are scattered, and page 0 is never used
    first = 0
    for i, count in enumerate(pages):
        table[i, :count] = order[first : first + count]
        first += count
    return PagedCache(keys, values, table, torch.tensor(lengths, dtype=torch.int32, device="cuda"), 1 / math.sqrt(dim))


def dense(cache, request):
    """Keys and values of one request as dense [tokens, kv_heads, dim] float tensors."""
    tokens = torch.arange(int(cache.lengths[request]), device="cuda")
    pages = cache.table[request, tokens // BLOCK_SIZE].long()
    return cache.keys[pages, tokens % BLOCK_SIZE].float(), cache.values[pages, tokens % BLOCK_SIZE].float()


def relative_error(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-6))


def clear_choice(state, query, top):
    """Heads whose top chunks do not hang on a near tie.

    Rounding of the stored gradients may swap two chunks whose log-masses differ by less than 1e-2."""
    heads = state.masses.shape[0]
    if top == 0 or top >= state.masses.shape[1]:
        return torch.ones(heads, dtype=torch.bool, device=query.device)
    updated = state.masses + torch.einsum("hcd,hd->hc", state.gradients, query - state.query)
    best = updated.topk(top + 1, dim=-1).values
    return ~(best[:, top - 1] - best[:, top] < 1e-2)


@pytest.fixture(scope="module", params=SHAPES, ids=lambda s: "x".join(map(str, s)))
def problem(request):
    heads, kv_heads, dim = request.param
    torch.manual_seed(0)
    cache = paged_cache(LENGTHS, kv_heads, dim)
    read_query = 1.5 * torch.randn(len(LENGTHS), heads, dim, device="cuda", dtype=torch.bfloat16)
    moved_query = read_query + 0.5 * torch.randn_like(read_query)
    return cache, read_query, moved_query


def reference_state(cache, read_query, config, request):
    keys, values = dense(cache, request)
    return reference.read(read_query[request].float(), keys, values, config.chunks, config.sinks, config.window)


@pytest.mark.parametrize("chunks", [1, 32, 128])
def test_read_matches_the_reference(problem, chunks):
    cache, read_query, _ = problem
    config = ROLM(chunks=chunks)
    state = read(read_query, cache, config)
    assert torch.equal(state.query, read_query)
    for request in range(len(LENGTHS)):
        expected = reference_state(cache, read_query, config, request)
        filled = torch.isfinite(expected.masses)
        assert torch.equal(state.masses[request] > -1e29, filled)
        assert torch.allclose(state.masses[request][filled], expected.masses[filled], atol=2e-3)
        assert relative_error(state.outputs[request], expected.outputs) < 2e-3
        assert relative_error(state.gradients[request], expected.gradients) < 2e-3


@pytest.mark.parametrize("top", [0, 1, 2])
@pytest.mark.parametrize("chunks", [1, 32, 128])
@pytest.mark.parametrize("moved", [False, True], ids=["at-the-read", "moved-query"])
def test_route_matches_the_reference(problem, chunks, top, moved):
    cache, read_query, moved_query = problem
    query = moved_query if moved else read_query
    config = ROLM(chunks=chunks)
    out = torch.zeros_like(query)
    route(query, cache, read(read_query, cache, config), config, out, top)
    assert torch.isfinite(out).all()
    for request in range(len(LENGTHS)):
        keys, values = dense(cache, request)
        state = reference_state(cache, read_query, config, request)
        expected = reference.route(query[request].float(), state, keys, values, config.sinks, config.window, top)
        clear = clear_choice(state, query[request].float(), top)
        assert relative_error(out[request][clear], expected[clear]) < 8e-3


def test_at_the_query_of_the_read_every_number_of_chunks_gives_exact_attention(problem):
    cache, read_query, _ = problem
    exact = None
    for chunks in (1, 32, 128):
        config = ROLM(chunks=chunks)
        out = torch.zeros_like(read_query)
        route(read_query, cache, read(read_query, cache, config), config, out, top=0)
        exact = out if exact is None else exact
        assert relative_error(out, exact) < 4e-3


def test_route_accepts_a_query_that_is_a_view_of_a_larger_buffer(problem):
    cache, read_query, moved_query = problem
    heads, dim = moved_query.shape[1:]
    buffer = torch.zeros(len(LENGTHS), 2 * heads * dim, device="cuda", dtype=moved_query.dtype)
    buffer[:, : heads * dim] = moved_query.reshape(len(LENGTHS), -1)
    config = ROLM(chunks=32)
    state = read(read_query, cache, config)
    expected, out = torch.zeros_like(moved_query), torch.zeros_like(moved_query)
    route(moved_query, cache, state, config, expected, top=1)
    route(buffer.view(len(LENGTHS), 2 * heads, dim)[:, :heads], cache, state, config, out, top=1)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("frozen", [False, True])
def test_reuse_reads_once_and_routes_afterwards(problem, frozen):
    cache, read_query, moved_query = problem
    config = ROLM(chunks=32, top=1, reads=(1,), frozen=frozen)
    reuse = Reuse(config, loops=3)
    read_out, routed = torch.zeros_like(read_query), torch.zeros_like(moved_query)
    reuse.attend("layer", 0, read_query, cache, read_out)
    reuse.attend("layer", 1, moved_query, cache, routed)
    for request in range(len(LENGTHS)):
        keys, values = dense(cache, request)
        state = reference_state(cache, read_query, config, request)
        if frozen:  # the weights of the read are kept: the gradients are zero
            state = state._replace(gradients=torch.zeros_like(state.gradients))
        assert (
            relative_error(
                read_out[request], reference.route(read_query[request].float(), state, keys, values, config.sinks, config.window)
            )
            < 8e-3
        )
        expected = reference.route(moved_query[request].float(), state, keys, values, config.sinks, config.window, top=1)
        assert relative_error(routed[request], expected) < 8e-3


@pytest.mark.parametrize("top", [0, 1])
def test_the_padding_of_a_decode_graph_is_left_alone(problem, top):
    """vLLM pads the batch of a CUDA graph with requests of length 0 whose page numbers are -1."""
    cache, read_query, moved_query = problem
    config = ROLM()
    padded = cache._replace(
        table=torch.cat([cache.table, torch.full_like(cache.table[:2], -1)]),
        lengths=torch.cat([cache.lengths, torch.zeros_like(cache.lengths[:2])]),
    )
    expected = torch.zeros_like(moved_query)
    route(moved_query, cache, read(read_query, cache, config), config, expected, top)
    out = torch.zeros_like(torch.cat([moved_query, moved_query[:2]]))
    state = read(torch.cat([read_query, read_query[:2]]), padded, config)
    route(torch.cat([moved_query, moved_query[:2]]), padded, state, config, out, top)
    assert torch.equal(out[: len(LENGTHS)], expected)
    assert (state.masses[len(LENGTHS) :] < -1e29).all()
