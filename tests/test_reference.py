"""The plain PyTorch version of ROLM: exact where the paper says it is exact, and inside the error bound of Proposition 1."""
import math

import pytest
import torch

from rolm import reference

SINKS, WINDOW = 2, 3


def problem(generator, distant, heads=2, kv_heads=1, dim=4, scale=1.0):
    tokens = SINKS + distant + WINDOW + 1
    keys = torch.randn(tokens, kv_heads, dim, generator=generator, dtype=torch.float64) * scale
    values = torch.randn(tokens, kv_heads, dim, generator=generator, dtype=torch.float64)
    query = torch.randn(heads, dim, generator=generator, dtype=torch.float64) * scale
    return query, keys, values


def exact_output(query, keys, values):
    heads = query.shape[0]
    scores = torch.einsum("hd,thd->ht", query, reference._expand(keys, heads)) / math.sqrt(query.shape[-1])
    return torch.einsum("ht,thd->hd", scores.softmax(-1), reference._expand(values, heads))


def test_one_key_per_chunk_is_exact_attention():
    generator = torch.Generator().manual_seed(0)
    query, keys, values = problem(generator, distant=16, heads=4, kv_heads=2)
    read_query = query + 0.1
    state = reference.read(read_query, keys, values, chunks=16, sinks=SINKS, window=WINDOW)
    output = reference.route(query, state, keys, values, SINKS, WINDOW)
    assert torch.allclose(output, exact_output(query, keys, values), atol=1e-10)


@pytest.mark.parametrize("chunks", [1, 3, 8])
@pytest.mark.parametrize("top", [0, 1])
def test_the_query_of_the_read_gives_exact_attention(chunks, top):
    generator = torch.Generator().manual_seed(1)
    query, keys, values = problem(generator, distant=24, heads=4, kv_heads=2)
    state = reference.read(query, keys, values, chunks, SINKS, WINDOW)
    output = reference.route(query, state, keys, values, SINKS, WINDOW, top)
    assert torch.allclose(output, exact_output(query, keys, values), atol=1e-10)


def test_chunks_have_equal_length_and_the_last_one_is_shorter():
    ranges = reference.chunk_ranges(tokens=4 + 10 + 60 + 1, sinks=4, window=60, chunks=4)
    assert [(r.start, r.stop) for r in ranges] == [(4, 7), (7, 10), (10, 13), (13, 14)]
    assert [len(r) for r in reference.chunk_ranges(10, 4, 60, 3)] == [0, 0, 0]


def test_proposition_1_on_random_cases():
    generator = torch.Generator().manual_seed(2)
    for case in range(3000):
        chunks = int(torch.randint(2, 9, (), generator=generator))
        distant = chunks * int(torch.randint(1, 6, (), generator=generator))
        scale = [0.3, 1.0, 3.0][case % 3]
        query, keys, values = problem(generator, distant, heads=1, scale=scale)
        read_query = query
        query = query + torch.randn_like(query) * [0.05, 0.3, 1.0, 3.0][case % 4]
        state = reference.read(read_query, keys, values, chunks, SINKS, WINDOW)
        exact = reference.read(query, keys, values, chunks, SINKS, WINDOW)
        change = torch.einsum("thd,hd->t", keys, query - read_query) / math.sqrt(keys.shape[-1])
        spreads = torch.stack(
            [
                change[r.start : r.stop].max() - change[r.start : r.stop].min()
                for r in reference.chunk_ranges(keys.shape[0], SINKS, WINDOW, chunks)
            ]
        )
        updated = state.masses + torch.einsum("hcd,hd->hc", state.gradients, query - read_query)
        error = exact.masses - updated
        assert (error >= -1e-9).all()
        assert (error[0] <= spreads**2 / 8 + 1e-9).all()
        top = int(updated.argmax())
        rho = torch.cat([spreads[:top], spreads[top + 1 :]]).max()
        distance = torch.cdist(values[:, 0], values[:, 0]).max()
        bound = (torch.tanh(rho / 4) + torch.tanh(rho**2 / 32)) * distance
        output = reference.route(query, state, keys, values, SINKS, WINDOW, top=1)
        assert torch.linalg.norm(output - exact_output(query, keys, values)) <= bound + 1e-9


def test_splitting_chunks_never_raises_the_largest_spread():
    generator = torch.Generator().manual_seed(3)
    for _ in range(200):
        query, keys, values = problem(generator, distant=64, heads=1, scale=2.0)
        change = torch.einsum("thd,hd->t", keys, torch.randn_like(query)) / 2
        largest = []
        for chunks in (1, 2, 4, 8, 16, 32, 64):
            ranges = reference.chunk_ranges(keys.shape[0], SINKS, WINDOW, chunks)
            largest.append(max(float(change[r.start : r.stop].max() - change[r.start : r.stop].min()) for r in ranges))
        assert all(finer <= coarser + 1e-12 for coarser, finer in zip(largest, largest[1:]))
