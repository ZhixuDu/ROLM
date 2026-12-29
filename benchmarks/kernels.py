"""GPU time of the ROLM read and router, relative to a full FlashAttention read of the same paged cache, for three model shapes.

Needs an idle GPU: on a shared card, time slicing inflates every kernel that runs longer than about a millisecond.
The ratios then mean nothing.
Each number is the median over several rounds of the median GPU time per kernel. Needs vLLM, for its FlashAttention.

usage: python benchmarks/kernels.py --out kernels.json [--rounds 5] [--batch-scale 1.0]
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable

import torch
from torch.profiler import ProfilerActivity, profile
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func, get_flash_attn_version

from rolm.config import ROLM
from rolm.kernels import read, route
from rolm.reuse import PagedCache

BLOCK_SIZE = 16
# name: (query heads, key-value heads, dim, requests, context length)
SHAPES = {"55h_55kv_96d": (55, 55, 96, 32, 3800), "32h_8kv_64d": (32, 8, 64, 64, 3800), "24h_8kv_128d": (24, 8, 128, 16, 65536)}


def paged_cache(requests: int, context: int, kv_heads: int, dim: int) -> PagedCache:
    pages = math.ceil(context / BLOCK_SIZE)
    keys = torch.randn(requests * pages + 1, BLOCK_SIZE, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    table = (torch.randperm(requests * pages, device="cuda") + 1).view(requests, pages).to(torch.int32)
    lengths = torch.full((requests,), context, dtype=torch.int32, device="cuda")
    return PagedCache(keys, torch.randn_like(keys), table, lengths, 1 / math.sqrt(dim))


def gpu_ms(function: Callable[[], object], repeats: int = 20) -> float:
    """GPU time of one call, in milliseconds: the median time of each kernel, summed over the kernels of the call."""
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        for _ in range(repeats):
            function()
        torch.cuda.synchronize()
    times: dict[str, list[float]] = {}
    for event in profiler.events():
        if event.device_type.name == "CUDA":
            times.setdefault(event.name, []).append(event.device_time)
    return sum(sorted(t)[len(t) // 2] * len(t) / repeats for t in times.values()) / 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-scale", type=float, default=1.0, help="scales the number of requests, to fit a smaller card")
    args = parser.parse_args()
    version = get_flash_attn_version()
    results = {}
    for name, (heads, kv_heads, dim, requests, context) in SHAPES.items():
        requests = max(1, int(requests * args.batch_scale))
        cache = paged_cache(requests, context, kv_heads, dim)
        query = torch.randn(requests, heads, dim, device="cuda", dtype=torch.bfloat16)
        out = torch.zeros_like(query)
        starts = torch.arange(requests + 1, dtype=torch.int32, device="cuda")
        jobs: dict[str, Callable[[], object]] = {
            "flash_attention": lambda: flash_attn_varlen_func(
                q=query,
                k=cache.keys,
                v=cache.values,
                cu_seqlens_q=starts,
                max_seqlen_q=1,
                seqused_k=cache.lengths,
                max_seqlen_k=context,
                softmax_scale=cache.scale,
                causal=True,
                block_table=cache.table,
                fa_version=version,
            )
        }
        for chunks in (1, 32, 128):
            config = ROLM(chunks=chunks)
            state = read(query, cache, config)
            jobs[f"read_{chunks}_chunks"] = lambda config=config: read(query, cache, config)
            jobs[f"route_{chunks}_chunks"] = lambda config=config, state=state: route(query, cache, state, config, out, top=0)
        config = ROLM(chunks=128)
        state = read(query, cache, config)
        jobs["route_128_chunks_top_1"] = lambda: route(query, cache, state, config, out, top=1)
        rounds = [{job: gpu_ms(function) for job, function in jobs.items()} for _ in range(args.rounds)]
        median = {job: sorted(r[job] for r in rounds)[len(rounds) // 2] for job in jobs}
        results[name] = {
            "requests": requests,
            "context": context,
            "ms": median,
            "relative_to_flash_attention": {job: ms / median["flash_attention"] for job, ms in median.items()},
        }
        print(name, {job: round(ratio, 3) for job, ratio in results[name]["relative_to_flash_attention"].items()}, flush=True)
        del cache, jobs, state
        torch.cuda.empty_cache()
    with open(args.out, "w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
