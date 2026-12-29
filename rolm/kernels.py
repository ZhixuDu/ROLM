"""The two GPU kernels of ROLM, written in Triton for one decoding token per request and a paged key-value cache.

`read` makes one pass over the distant keys and stores, for every chunk and query head, the output, the log-mass and its gradient.
`route` updates all log-masses with one dot product per chunk, reads the top chunks again, and mixes the stored outputs with exact attention
over the near tokens.

Both kernels serve all query heads of a key-value head in one program, so a key and a value tile is loaded once per group of query heads.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from rolm.config import MAX_SINKS, ROLM
from rolm.types import ChunkState, PagedCache

ROWS = 16  # rows of a matrix product on a tensor core; query heads and chunks fill them
MIN_PROGRAMS_PER_HEAD = 8


@triton.jit
def _read_kernel(
    QUERY,
    KEYS,
    VALUES,
    TABLE,
    LENGTHS,
    OUTPUTS,
    GRADIENTS,
    MASSES,
    query_stride_request,
    query_stride_head,
    key_stride_block,
    key_stride_offset,
    key_stride_head,
    value_stride_block,
    value_stride_offset,
    value_stride_head,
    table_stride,
    KV_HEADS,
    GROUP,
    SINKS,
    WINDOW,
    scale,
    BLOCK_SIZE: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_PER_PROGRAM: tl.constexpr,
    DIM: tl.constexpr,
    DIM_PAD: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The ROWS rows of the matrix products are (query head, chunk) pairs. One program covers CHUNKS_PER_PROGRAM
    # neighbouring chunks for all query heads of one key-value head. A key enters the row of its own chunk with
    # its softmax weight and all other rows with weight zero, so a single pass over the keys serves all chunks.
    program = tl.program_id(0)
    programs_per_head = CHUNKS // CHUNKS_PER_PROGRAM
    request_head, part = program // programs_per_head, program % programs_per_head
    request, kv_head = request_head // KV_HEADS, request_head % KV_HEADS
    row = tl.arange(0, ROWS)
    group_index, chunk_index = row // CHUNKS_PER_PROGRAM, row % CHUNKS_PER_PROGRAM
    row_valid = group_index < GROUP
    dim = tl.arange(0, DIM_PAD)
    dim_valid = dim < DIM
    head = kv_head * GROUP + group_index
    query = tl.load(
        QUERY + request * query_stride_request + head[:, None] * query_stride_head + dim[None, :],
        mask=row_valid[:, None] & dim_valid[None, :],
        other=0.0,
    )
    distant_end = tl.load(LENGTHS + request) - 1 - WINDOW
    distant_count = tl.maximum(distant_end - SINKS, 0)
    chunk_length = tl.maximum((distant_count + CHUNKS - 1) // CHUNKS, 1)
    begin = SINKS + part * CHUNKS_PER_PROGRAM * chunk_length
    end = tl.minimum(begin + CHUNKS_PER_PROGRAM * chunk_length, distant_end)
    running_max = tl.full([ROWS], -float("inf"), tl.float32)
    running_sum = tl.zeros([ROWS], dtype=tl.float32)
    accumulated_value = tl.zeros([ROWS, DIM_PAD], dtype=tl.float32)
    accumulated_key = tl.zeros([ROWS, DIM_PAD], dtype=tl.float32)
    for start in range(begin, end, TILE):
        token = start + tl.arange(0, TILE)
        token_valid = token < end
        block = tl.load(TABLE + request * table_stride + token // BLOCK_SIZE, mask=token_valid, other=0).to(tl.int64)
        offset = (token % BLOCK_SIZE).to(tl.int64)
        key = tl.load(
            KEYS + block[:, None] * key_stride_block + offset[:, None] * key_stride_offset + kv_head * key_stride_head + dim[None, :],
            mask=token_valid[:, None] & dim_valid[None, :],
            other=0.0,
        )
        value = tl.load(
            VALUES
            + block[:, None] * value_stride_block
            + offset[:, None] * value_stride_offset
            + kv_head * value_stride_head
            + dim[None, :],
            mask=token_valid[:, None] & dim_valid[None, :],
            other=0.0,
        )
        owns = token_valid[None, :] & (((token - begin) // chunk_length)[None, :] == chunk_index[:, None])
        score = tl.where(owns, tl.dot(query, tl.trans(key)) * scale, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(score, 1))
        reference_max = tl.where(new_max == -float("inf"), 0.0, new_max)  # a row whose chunk has not started yet stays empty
        rescale = tl.where(running_max == -float("inf"), 0.0, tl.exp(running_max - reference_max))
        weight = tl.exp(score - reference_max[:, None])
        running_sum = running_sum * rescale + tl.sum(weight, 1)
        weight_low = weight.to(key.dtype)
        accumulated_value = accumulated_value * rescale[:, None] + tl.dot(weight_low, value)
        accumulated_key = accumulated_key * rescale[:, None] + tl.dot(weight_low, key)
        running_max = new_max
    non_empty = running_sum > 0
    inverse = tl.where(non_empty, 1.0 / tl.where(non_empty, running_sum, 1.0), 0.0)
    slot = (request * KV_HEADS * GROUP + head) * CHUNKS + part * CHUNKS_PER_PROGRAM + chunk_index
    store_mask = row_valid[:, None] & dim_valid[None, :]
    tl.store(
        OUTPUTS + slot[:, None] * DIM + dim[None, :], (accumulated_value * inverse[:, None]).to(OUTPUTS.dtype.element_ty), mask=store_mask
    )
    tl.store(
        GRADIENTS + slot[:, None] * DIM + dim[None, :],
        (accumulated_key * inverse[:, None] * scale).to(GRADIENTS.dtype.element_ty),
        mask=store_mask,
    )
    log_mass = tl.where(non_empty, running_max + tl.log(tl.where(non_empty, running_sum, 1.0)), -1e30)
    tl.store(MASSES + slot, log_mass, mask=row_valid)


def read(query: torch.Tensor, cache: PagedCache, config: ROLM, tile: int = 64, num_warps: int = 4) -> ChunkState:
    """Reads all chunks at `query` [requests, heads, dim] and returns what the router needs in later loops."""
    requests, heads, dim = query.shape
    kv_heads = cache.keys.shape[2]
    group = heads // kv_heads
    if group > ROWS or cache.keys.stride(-1) != 1 or cache.values.stride(-1) != 1 or query.stride(-1) != 1:
        raise ValueError("at most 16 query heads per key-value head, and a last dimension with stride 1")
    chunks = config.chunks
    per_program = ROWS // triton.next_power_of_2(group)
    while chunks % per_program or chunks // per_program < MIN_PROGRAMS_PER_HEAD and per_program > 1:
        per_program //= 2
    outputs = torch.empty(requests, heads, chunks, dim, device=query.device, dtype=torch.float16)
    gradients = torch.empty_like(outputs)
    masses = torch.empty(requests, heads, chunks, device=query.device, dtype=torch.float32)
    _read_kernel[(requests * kv_heads * (chunks // per_program),)](
        query,
        cache.keys,
        cache.values,
        cache.table,
        cache.lengths,
        outputs,
        gradients,
        masses,
        query.stride(0),
        query.stride(1),
        cache.keys.stride(0),
        cache.keys.stride(1),
        cache.keys.stride(2),
        cache.values.stride(0),
        cache.values.stride(1),
        cache.values.stride(2),
        cache.table.stride(0),
        kv_heads,
        group,
        config.sinks,
        config.window,
        cache.scale,
        BLOCK_SIZE=cache.keys.shape[1],
        CHUNKS=chunks,
        CHUNKS_PER_PROGRAM=per_program,
        DIM=dim,
        DIM_PAD=triton.next_power_of_2(dim),
        TILE=tile,
        ROWS=ROWS,
        num_warps=num_warps,
    )
    return ChunkState(query.clone(memory_format=torch.contiguous_format), outputs, gradients, masses)


@triton.jit
def _route_kernel(
    QUERY,
    KEYS,
    VALUES,
    TABLE,
    LENGTHS,
    READ_QUERY,
    OUTPUTS,
    GRADIENTS,
    MASSES,
    OUT,
    query_stride_request,
    query_stride_head,
    key_stride_block,
    key_stride_offset,
    key_stride_head,
    value_stride_block,
    value_stride_offset,
    value_stride_head,
    table_stride,
    out_stride_request,
    out_stride_head,
    KV_HEADS,
    SINKS,
    WINDOW,
    scale,
    GROUP: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    DIM_PAD: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
    SINK_PAD: tl.constexpr,
    TOP: tl.constexpr,
    TOP_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    request, kv_head = program // KV_HEADS, program % KV_HEADS
    group_index = tl.arange(0, ROWS)
    row_valid = group_index < GROUP
    dim = tl.arange(0, DIM_PAD)
    dim_valid = dim < DIM
    head = kv_head * GROUP + group_index
    query = tl.load(
        QUERY + request * query_stride_request + head[:, None] * query_stride_head + dim[None, :],
        mask=row_valid[:, None] & dim_valid[None, :],
        other=0.0,
    )
    current = tl.load(LENGTHS + request) - 1
    window_start = tl.maximum(current - WINDOW, 0)

    # Near part 1: the sinks, which sit in the first page of the request.
    sink = tl.arange(0, SINK_PAD)
    sink_valid = sink < tl.minimum(SINKS, window_start)
    first_block = tl.load(TABLE + request * table_stride).to(tl.int64)
    sink_key = tl.load(
        KEYS + first_block * key_stride_block + sink[:, None].to(tl.int64) * key_stride_offset + kv_head * key_stride_head + dim[None, :],
        mask=sink_valid[:, None] & dim_valid[None, :],
        other=0.0,
    )
    sink_value = tl.load(
        VALUES
        + first_block * value_stride_block
        + sink[:, None].to(tl.int64) * value_stride_offset
        + kv_head * value_stride_head
        + dim[None, :],
        mask=sink_valid[:, None] & dim_valid[None, :],
        other=0.0,
    )
    sink_score = tl.where(sink_valid[None, :], tl.dot(query, tl.trans(sink_key)) * scale, -float("inf"))
    running_max = tl.max(sink_score, 1)
    sink_weight = tl.exp(sink_score - tl.where(running_max == -float("inf"), 0.0, running_max)[:, None])
    running_sum = tl.sum(sink_weight, 1)
    accumulated = tl.dot(sink_weight.to(sink_value.dtype), sink_value)

    # Near part 2: the window and the current token.
    for start in range(window_start, current + 1, TILE):
        token = start + tl.arange(0, TILE)
        token_valid = token <= current
        block = tl.load(TABLE + request * table_stride + token // BLOCK_SIZE, mask=token_valid, other=0).to(tl.int64)
        offset = (token % BLOCK_SIZE).to(tl.int64)
        key = tl.load(
            KEYS + block[:, None] * key_stride_block + offset[:, None] * key_stride_offset + kv_head * key_stride_head + dim[None, :],
            mask=token_valid[:, None] & dim_valid[None, :],
            other=0.0,
        )
        value = tl.load(
            VALUES
            + block[:, None] * value_stride_block
            + offset[:, None] * value_stride_offset
            + kv_head * value_stride_head
            + dim[None, :],
            mask=token_valid[:, None] & dim_valid[None, :],
            other=0.0,
        )
        score = tl.where(token_valid[None, :], tl.dot(query, tl.trans(key)) * scale, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(score, 1))
        rescale = tl.exp(running_max - new_max)
        weight = tl.exp(score - new_max[:, None])
        running_sum = running_sum * rescale + tl.sum(weight, 1)
        accumulated = accumulated * rescale[:, None] + tl.dot(weight.to(value.dtype), value)
        running_max = new_max

    # The chunks, one query head at a time: update the log-masses, read the top chunks again, mix.
    chunk = tl.arange(0, CHUNKS)
    for i in tl.static_range(GROUP):
        head_i = kv_head * GROUP + i
        slot = request * KV_HEADS * GROUP + head_i
        query_i = tl.load(QUERY + request * query_stride_request + head_i * query_stride_head + dim, mask=dim_valid, other=0.0)
        query_i = query_i.to(tl.float32)
        read_query = tl.load(READ_QUERY + slot * DIM + dim, mask=dim_valid, other=0.0).to(tl.float32)
        base = slot * CHUNKS
        gradient = tl.load(GRADIENTS + (base + chunk)[:, None] * DIM + dim[None, :], mask=dim_valid[None, :], other=0.0).to(tl.float32)
        mass = tl.load(MASSES + base + chunk)
        # first-order update of every log-mass: one dot product per chunk
        mass = tl.where(mass > -1e29, mass + tl.sum(gradient * (query_i - read_query)[None, :], 1), mass)
        picked = group_index == i
        max_i = tl.max(tl.where(picked, running_max, -float("inf")), 0)
        sum_i = tl.sum(tl.where(picked, running_sum, 0.0), 0)
        accumulated_i = tl.sum(tl.where(picked[:, None], accumulated, 0.0), 0)
        if TOP > 0:
            # The top chunk is the one with the largest updated log-mass: the stored log-mass would pick the same chunk in every loop.
            distant_end = tl.maximum(current - WINDOW, SINKS)
            chunk_length = (distant_end - SINKS + CHUNKS - 1) // CHUNKS
            for _ in tl.static_range(TOP):
                top_chunk = tl.argmax(mass, 0)
                begin = SINKS + top_chunk * chunk_length
                # A short context may have fewer chunks with keys than TOP. Then no chunk is left to read.
                end = tl.where(tl.max(mass, 0) > -1e29, tl.minimum(begin + chunk_length, distant_end), begin)
                for start in range(begin, end, TOP_TILE):
                    token = start + tl.arange(0, TOP_TILE)
                    token_valid = token < end
                    block = tl.load(TABLE + request * table_stride + token // BLOCK_SIZE, mask=token_valid, other=0).to(tl.int64)
                    offset = (token % BLOCK_SIZE).to(tl.int64)
                    key = tl.load(
                        KEYS
                        + block[:, None] * key_stride_block
                        + offset[:, None] * key_stride_offset
                        + kv_head * key_stride_head
                        + dim[None, :],
                        mask=token_valid[:, None] & dim_valid[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    value = tl.load(
                        VALUES
                        + block[:, None] * value_stride_block
                        + offset[:, None] * value_stride_offset
                        + kv_head * value_stride_head
                        + dim[None, :],
                        mask=token_valid[:, None] & dim_valid[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    score = tl.where(token_valid, tl.sum(key * query_i[None, :], 1) * scale, -float("inf"))
                    new_max = tl.maximum(max_i, tl.max(score, 0))
                    rescale = tl.exp(max_i - new_max)
                    weight = tl.exp(score - new_max)
                    sum_i = sum_i * rescale + tl.sum(weight, 0)
                    accumulated_i = accumulated_i * rescale + tl.sum(weight[:, None] * value, 0)
                    max_i = new_max
                # the exact output of this chunk is now part of the near sums, so its stored output must not count
                mass = tl.where(chunk == top_chunk, -1e30, mass)
        top_mass = tl.maximum(max_i, tl.max(mass, 0))
        near_weight = tl.exp(max_i - top_mass)
        chunk_weight = tl.exp(mass - top_mass)
        stored = tl.load(OUTPUTS + (base + chunk)[:, None] * DIM + dim[None, :], mask=dim_valid[None, :], other=0.0).to(tl.float32)
        result = (accumulated_i * near_weight + tl.sum(stored * chunk_weight[:, None], 0)) / (sum_i * near_weight + tl.sum(chunk_weight, 0))
        tl.store(OUT + request * out_stride_request + head_i * out_stride_head + dim, result.to(OUT.dtype.element_ty), mask=dim_valid)


def route(
    query: torch.Tensor, cache: PagedCache, state: ChunkState, config: ROLM, out: torch.Tensor, top: int, tile: int = 64, num_warps: int = 4
) -> None:
    """Writes the attention output at `query` to `out` (both [requests, heads, dim]) from the stored `state`.

    The `top` chunks of every query head are read again."""
    requests, heads, dim = query.shape
    kv_heads = cache.keys.shape[2]
    chunks = state.outputs.shape[2]
    if not all(tensor.is_contiguous() for tensor in state):
        raise ValueError("the state must be contiguous")
    _route_kernel[(requests * kv_heads,)](
        query,
        cache.keys,
        cache.values,
        cache.table,
        cache.lengths,
        state.query,
        state.outputs,
        state.gradients,
        state.masses,
        out,
        query.stride(0),
        query.stride(1),
        cache.keys.stride(0),
        cache.keys.stride(1),
        cache.keys.stride(2),
        cache.values.stride(0),
        cache.values.stride(1),
        cache.values.stride(2),
        cache.table.stride(0),
        out.stride(0),
        out.stride(1),
        kv_heads,
        config.sinks,
        config.window,
        cache.scale,
        GROUP=heads // kv_heads,
        CHUNKS=chunks,
        BLOCK_SIZE=cache.keys.shape[1],
        DIM=dim,
        DIM_PAD=triton.next_power_of_2(dim),
        TILE=tile,
        ROWS=ROWS,
        SINK_PAD=MAX_SINKS,
        TOP=min(top, chunks),
        TOP_TILE=32,
        num_warps=num_warps,
    )
