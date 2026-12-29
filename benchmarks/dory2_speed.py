"""Decode step time of Nemotron-Labs Dory2.0-4B at several context lengths, with exact attention or ROLM.

Every request is a prompt of random tokens. The step time is (time for 1 + N new tokens - time for 1 new token) / N, both measured on a
warm prefix cache, so the difference is N decode steps. Run it on an idle card: the numbers of a shared card do not mean anything.

    python benchmarks/dory2_speed.py --attention rolm --out rolm.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # so that torch.cuda.synchronize waits for the engine

import torch

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--attention", choices=["exact", "rolm"], required=True)
    parser.add_argument("--rolm", default="{}", help='JSON settings of ROLM, for example \'{"reads": [1, 2]}\' for two reads')
    parser.add_argument("--contexts", type=int, nargs="+", default=[16384, 65536, 131072])
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--memory", type=float, default=0.9, help="share of the card that vLLM may use")
    parser.add_argument("--out", required=True, help="JSON file for the results")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    options = {"n_recurrent_loops": args.loops, "recurrent_kv_cache_mode": "last_loop"}
    if args.attention == "rolm":
        options["rolm"] = json.loads(args.rolm)
    llm = LLM(
        model=MODEL, trust_remote_code=True, dtype="bfloat16", max_model_len=max(args.contexts) + args.new_tokens + 16,
        gpu_memory_utilization=args.memory, max_num_seqs=args.requests, enable_prefix_caching=True, seed=0, hf_overrides=options,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    generator = torch.Generator().manual_seed(0)
    results = []
    for context in args.contexts:
        prompts = [{"prompt_token_ids": torch.randint(1000, 30000, (context,), generator=generator).tolist()} for _ in range(args.requests)]
        llm.generate(prompts, SamplingParams(max_tokens=1, ignore_eos=True), use_tqdm=False)  # fills the prefix cache
        seconds: dict[int, list[float]] = {}
        for new_tokens in (1, 1 + args.new_tokens, 1, 1 + args.new_tokens):
            torch.cuda.synchronize()
            start = time.time()
            llm.generate(prompts, SamplingParams(max_tokens=new_tokens, ignore_eos=True), use_tqdm=False)
            torch.cuda.synchronize()
            seconds.setdefault(new_tokens, []).append(time.time() - start)
        step = (min(seconds[1 + args.new_tokens]) - min(seconds[1])) / args.new_tokens
        results.append({
            "attention": args.attention, "rolm": json.loads(args.rolm) if args.attention == "rolm" else None, "loops": args.loops, "context": context, "requests": args.requests, "new_tokens": args.new_tokens,
            "decode_step_seconds": step, "tokens_per_second": args.requests / step,
        })
        print(json.dumps(results[-1]), flush=True)
    with open(args.out, "w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
