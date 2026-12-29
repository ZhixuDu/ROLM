"""Decode speed: C requests with prompts of about P tokens, 256 new tokens each, end-of-text ignored.

Run:  python benchmarks/speed.py --model MODEL --attention rolm -C 64 -P 3700

The prompts are passkey prompts (benchmarks/tasks.py). All C requests enter together and the engine runs until the last one is done.
The script prints the median time between two consecutive tokens of one request, over all requests,
and the generated tokens per second of the whole run.
Use an idle card. Another process on the same GPU, even a light one, changes both numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # the engine steps in this process, so every token gets a time stamp
from accuracy import add_engine_arguments, make_llm
from tasks import passkey_examples

NEW_TOKENS = 256
WARMUP_REQUESTS = 2


def measure(llm, prompts: list[str]) -> dict:
    from vllm import SamplingParams
    llm.generate(prompts[:WARMUP_REQUESTS], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), use_tqdm=False)
    engine = llm.llm_engine
    params = SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)
    stamps: dict[str, list[float]] = {}
    start = time.perf_counter()
    for i, prompt in enumerate(prompts):
        engine.add_request(str(i), prompt, params)
        stamps[str(i)] = []
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter() - start
        for o in outputs:
            seen = stamps[o.request_id]
            seen.extend([now] * (len(o.outputs[0].token_ids) - len(seen)))
    wall = time.perf_counter() - start
    gaps = sorted(b - a for t in stamps.values() for a, b in zip(t, t[1:]))
    median = gaps[int(round(0.5 * (len(gaps) - 1)))]
    generated = sum(len(t) for t in stamps.values())
    return {"requests": len(prompts), "generated_tokens": generated, "wall_s": wall, "tokens_per_s": generated / wall,
            "median_time_between_tokens_s": median}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_engine_arguments(parser)
    parser.add_argument("-C", type=int, default=64, help="requests, all in flight together")
    parser.add_argument("-P", type=int, default=3700, help="prompt length in tokens")
    parser.add_argument("--out", help="JSON file for the numbers")
    args = parser.parse_args()
    if not args.model:
        parser.error("--model is required")
    args.max_model_len = max(args.max_model_len, args.P + 400) if args.P > 4000 else args.max_model_len
    from transformers import AutoTokenizer
    llm = make_llm(args, args.C)
    prompts = [e.prompt for e in passkey_examples(AutoTokenizer.from_pretrained(args.model, trust_remote_code=True), args.C, args.P)]
    result = {"model": args.model, "attention": args.attention, "options": json.loads(args.options), "C": args.C, "P": args.P,
              **measure(llm, prompts)}
    step_ms = 1e3 * result["median_time_between_tokens_s"]
    print(f"C = {args.C}  P = {args.P}  {args.attention}: median time between tokens {step_ms:.2f} ms, "
          f"{result['tokens_per_s']:.1f} tokens/s")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
