"""Accuracy of one model with one attention method on one task, and the paired comparison of two runs.

Run:      python benchmarks/accuracy.py --model MODEL --task gsm8k --attention rolm --out rolm.json
Compare:  python benchmarks/accuracy.py --compare exact.json rolm.json

A run decodes greedily with offline vLLM on every example of the task and writes one JSON file with every answer and its score.
A comparison reads two such files with the same examples. It prints both scores, their difference (second minus first) and a paired test.
Right-or-wrong tasks (GSM8K, passkey) get the exact McNemar test and the count of examples lost and gained.
Graded tasks get a bootstrap interval (2,000 draws, examples resampled within each group) and the Wilcoxon signed-rank test.
Scores are percent, averaged over the groups of the task.
"""
from __future__ import annotations

import argparse
import json
from math import comb

import numpy as np
from scipy.stats import wilcoxon
from tasks import TASKS, Options

from rolm.reuse import METHODS

BOOTSTRAP_DRAWS = 2000


def add_engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", help="Hugging Face name or path of the model")
    parser.add_argument("--attention", choices=["exact", *METHODS], default="exact", help="attention of the looped layers for new tokens")
    parser.add_argument("--options", default="{}", help="JSON object merged into hf_overrides, for example '{\"mean_recurrence\": 16}'")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)


def make_llm(args: argparse.Namespace, max_num_seqs: int):
    from vllm import LLM
    overrides = {} if args.attention == "exact" else {args.attention: {}}
    overrides.update(json.loads(args.options))
    if others := [name for name in METHODS if name in overrides and name != args.attention]:
        raise SystemExit(f"--options sets {others[0]}: pass --attention {others[0]} as well")
    return LLM(model=args.model, trust_remote_code=True, dtype="bfloat16", max_model_len=args.max_model_len, max_num_seqs=max_num_seqs,
               gpu_memory_utilization=args.gpu_memory_utilization, seed=0, enable_prefix_caching=False, hf_overrides=overrides,
               compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})


def group_mean(scores: list[float], groups: list[str]) -> float:
    """percent, the mean of the group means"""
    values = np.array(scores, float)
    return 100 * float(np.mean([values[[g == name for g in groups]].mean() for name in sorted(set(groups))]))


def group_scores(scores: list[float], groups: list[str]) -> dict[str, float]:
    return {name: 100 * float(np.mean([s for s, g in zip(scores, groups) if g == name])) for name in sorted(set(groups))}


def decode_all(args: argparse.Namespace) -> dict:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    task = TASKS[args.task]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    examples = task.load(tokenizer, Options(args.data_dir, args.length))[:args.limit]
    llm = make_llm(args, args.max_num_seqs)
    params = [SamplingParams(temperature=0.0, max_tokens=e.max_new_tokens, stop=list(e.stop) or None) for e in examples]
    texts = [o.outputs[0].text for o in llm.generate([e.prompt for e in examples], params)]
    answers = [{"i": i, "group": e.group, "reference": e.reference, "text": t, "score": task.score(t, e)}
               for i, (e, t) in enumerate(zip(examples, texts))]
    return {"model": args.model, "task": args.task, "attention": args.attention, "options": json.loads(args.options), "binary": task.binary,
            "score": group_mean([a["score"] for a in answers], [a["group"] for a in answers]),
            "groups": group_scores([a["score"] for a in answers], [a["group"] for a in answers]), "answers": answers}


def mcnemar(lost: int, gained: int) -> float:
    """exact two-sided p-value of a sign test on the examples whose result changed"""
    changed = lost + gained
    return min(1.0, 2 * sum(comb(changed, i) for i in range(min(lost, gained) + 1)) / 2 ** changed) if changed else 1.0


def compare(first: dict, second: dict) -> dict:
    """paired test of the second run against the first (the baseline) on the same examples"""
    a, b = first["answers"], second["answers"]
    if first["task"] != second["task"] or [x["reference"] for x in a] != [x["reference"] for x in b]:
        raise SystemExit("the two files hold different examples")
    groups = [x["group"] for x in a]
    diff = np.array([y["score"] - x["score"] for x, y in zip(a, b)])
    out = {"first": first["score"], "second": second["score"], "change": group_mean(list(diff), groups), "n": len(a)}
    if first["binary"]:
        lost, gained = int((diff < 0).sum()), int((diff > 0).sum())
        return out | {"test": "mcnemar", "lost": lost, "gained": gained, "p": mcnemar(lost, gained)}
    names = sorted(set(groups))
    where = {name: np.array([i for i, g in enumerate(groups) if g == name]) for name in names}
    rng = np.random.default_rng(0)
    draws = [100 * np.mean([diff[rng.choice(where[name], len(where[name]))].mean() for name in names]) for _ in range(BOOTSTRAP_DRAWS)]
    changed = diff[diff != 0]
    return out | {"test": "wilcoxon", "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)),
                  "p": float(wilcoxon(changed).pvalue) if len(changed) else 1.0}


def show(paths: list[str]) -> None:
    runs = [json.load(open(p)) for p in paths]
    r = compare(*runs)
    for name, path, run in zip("AB", paths, runs):
        print(f"{name}  {path}  {run['task']}  {run['attention']}  score {run['score']:.2f}  (n = {r['n']:,})")
    print(f"B - A  {r['change']:+.2f} points")
    groups = [group_scores([x["score"] for x in run["answers"]], [x["group"] for x in run["answers"]]) for run in runs]
    if len(groups[0]) > 1:
        print(f"{'group':26s}{'A':>8s}{'B':>8s}{'B - A':>8s}")
        for name in groups[0]:
            print(f"{name:26s}{groups[0][name]:8.2f}{groups[1][name]:8.2f}{groups[1][name] - groups[0][name]:+8.2f}")
    if r["test"] == "mcnemar":
        print(f"lost {r['lost']} (right in A only), gained {r['gained']} (right in B only), exact McNemar p = {r['p']:.3g}")
    else:
        print(f"95% bootstrap interval [{r['low']:+.2f}, {r['high']:+.2f}] points, Wilcoxon p = {r['p']:.3g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_engine_arguments(parser)
    parser.add_argument("--task", choices=list(TASKS))
    parser.add_argument("--out", help="JSON file for the answers")
    parser.add_argument("--compare", nargs=2, metavar=("BASE", "OTHER"), help="compare two result files instead of running")
    parser.add_argument("--data-dir", help="ruler: the folder that benchmarks/ruler.sh made")
    parser.add_argument("--length", type=int, default=3800, help="passkey: prompt length in tokens (the paper: 3800, Llama also 8000)")
    parser.add_argument("--max-num-seqs", type=int, default=64, help="requests in flight")
    parser.add_argument("--limit", type=int, help="only the first examples, for a quick test")
    args = parser.parse_args()
    if args.compare:
        show(args.compare)
        return
    if not (args.model and args.task and args.out):
        parser.error("--model, --task and --out are required")
    result = decode_all(args)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"{args.task}  {args.attention}  score {result['score']:.2f}  ({len(result['answers']):,} examples)  -> {args.out}")


if __name__ == "__main__":
    main()
