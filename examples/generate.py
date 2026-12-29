"""Hides a pass key in a long filler text, asks a looped model for it, and times decoding with exact attention or with ROLM.

    python examples/generate.py --attention rolm --requests 8 --prompt-tokens 8000
"""
import argparse
import os
import random
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # the timing loop below steps the engine itself

from vllm import LLM, SamplingParams  # noqa: E402

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def passkey_prompts(llm: LLM, count: int, tokens: int) -> tuple[list[str], list[str]]:
    """Prompts of about `tokens` tokens. The pass key sits at a random depth of each."""
    tokenizer = llm.get_tokenizer()
    repeats = tokens // len(tokenizer(FILLER, add_special_tokens=False)["input_ids"])
    rng = random.Random(0)
    keys, prompts = [], []
    for _ in range(count):
        key = str(rng.randint(10000, 99999))
        cut = rng.randint(1, repeats - 1)
        text = FILLER * cut + f"The pass key is {key}. Remember it. {key} is the pass key. " + FILLER * (repeats - cut)
        keys.append(key)
        prompts.append(f"There is a pass key hidden in the text below. Find it.\n\n{text}\nWhat is the pass key? The pass key is")
    return keys, prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="smcleish/Recurrent-Llama-3.2-train-recurrence-32")
    parser.add_argument("--attention", choices=["exact", "rolm"], default="rolm")
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=4000)
    parser.add_argument("--memory", type=float, default=0.9, help="share of the GPU memory for vLLM")
    args = parser.parse_args()
    llm = LLM(
        model=args.model, trust_remote_code=True, dtype="bfloat16", max_model_len=args.prompt_tokens + 256, max_num_seqs=args.requests,
        gpu_memory_utilization=args.memory, hf_overrides={"rolm": {}} if args.attention == "rolm" else {},
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
    keys, prompts = passkey_prompts(llm, args.requests, args.prompt_tokens)
    engine = llm.llm_engine
    for i, prompt in enumerate(prompts):
        engine.add_request(str(i), prompt, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))
    answers, started, step_times = {}, set(), []
    while engine.has_unfinished_requests():
        begin = time.perf_counter()
        outputs = engine.step()
        elapsed = time.perf_counter() - begin
        started.update(o.request_id for o in outputs)
        if len(started) == args.requests:  # every prompt is read: all steps from here on decode
            step_times.append(elapsed)
        answers.update({o.request_id: o.outputs[0].text for o in outputs if o.finished})
    found = sum(key in answers[str(i)] for i, key in enumerate(keys))
    print(f"answer to the first request: {answers['0']!r} (its pass key is {keys[0]})")
    print(f"pass key found in {found} of {args.requests} requests")
    print(f"{1000 * statistics.median(step_times[1:]):.1f} ms per decode step (median time between tokens)")


if __name__ == "__main__":
    main()
