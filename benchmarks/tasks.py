"""The five accuracy tasks of the paper: prompts, stop strings, token limits and scorers.

Every task is one entry of `TASKS`: a loader that builds the examples and a scorer that turns the generated text of one example into a score
in [0, 1].
GSM8K, HotpotQA, LongBench-E and the passkey filler come from the Hugging Face Hub. RULER is generated with NVIDIA's code by `ruler.sh`.
The prompts, the stop strings and the scoring are fixed here, so that every run of every method sees exactly the same questions.
"""
from __future__ import annotations

import itertools
import json
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

STOP = ("Question:", "</s>", "<|im_end|>")
GSM8K_SHOTS = 5
HOTPOT_DEMOS = (2, 6)  # indices in the training split
HOTPOT_MAX_PROMPT = 4000
LONGBENCH_TASKS = ("hotpotqa_e", "2wikimqa_e", "multifieldqa_en_e", "qasper_e", "gov_report_e", "samsum_e", "passage_retrieval_en_e",
                   "passage_count_e")
LONGBENCH_MAX_PROMPT = 3500
RULER_TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
               "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
RULER_NEW_TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}
PASSKEY_EXAMPLES = 500
PASSKEY_SEED = 7
PASSKEY_NEW_TOKENS = 8
PASSKEY_FILLER = 3000


@dataclass(frozen=True)
class Example:
    prompt: str
    reference: str | list[str]
    max_new_tokens: int
    stop: tuple[str, ...]
    group: str  # scores are averaged over groups, each group counting once


@dataclass(frozen=True)
class Options:
    data_dir: str | None = None  # RULER: the folder that ruler.sh made
    length: int = 3800  # passkey: prompt length in tokens


@dataclass(frozen=True)
class Task:
    load: Callable[..., list[Example]]  # (tokenizer, Options) -> examples, in a fixed order
    score: Callable[[str, Example], float]
    binary: bool  # right or wrong (exact McNemar test), otherwise a graded score


def hub(path: str, name: str | None = None, **kwargs):
    from datasets import load_dataset
    return load_dataset(path, name, **kwargs)


# GSM8K

def number(text: str) -> str:
    text = text.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value == int(value) else str(value)


def last_number(text: str) -> str | None:
    found = re.findall(r"-?[\d,]*\.?\d+", text)
    return number(found[-1]) if found else None


def load_gsm8k(tok, options: Options) -> list[Example]:
    data = hub("openai/gsm8k", "main")
    shots = "".join(f"Question: {d['question']}\nAnswer: {d['answer']}\n\n" for d in data["train"].select(range(GSM8K_SHOTS)))
    final = lambda answer: answer.split("####")[-1].strip().replace(",", "")
    return [Example(shots + f"Question: {d['question']}\nAnswer:", final(d["answer"]), 256, STOP, "gsm8k") for d in data["test"]]


def score_gsm8k(text: str, example: Example) -> float:
    return float(last_number(text) == example.reference)


# HotpotQA, distractor setting, validation split

def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def hotpot_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction), normalize(reference)
    if pred in ("yes", "no", "noanswer") or ref in ("yes", "no", "noanswer"):
        return float(pred == ref)
    common = sum((Counter(pred.split()) & Counter(ref.split())).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred.split()), common / len(ref.split())
    return 2 * precision * recall / (precision + recall)


def passages(paragraphs: list[tuple[str, str]], question: str) -> str:
    context = "".join(f"Passage: {title}\n{text}\n\n" for title, text in paragraphs)
    return f"{context}Question: {question}\nAnswer:"


def load_hotpotqa(tok, options: Options) -> list[Example]:
    train = hub("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    demos = dict(enumerate(itertools.islice(train, max(HOTPOT_DEMOS) + 1)))
    prefix = "Answer each question with a short phrase taken from the passages.\n\n"
    for i in HOTPOT_DEMOS:
        d = demos[i]
        gold = set(d["supporting_facts"]["title"])
        paragraphs = [(t, "".join(s)) for t, s in zip(d["context"]["title"], d["context"]["sentences"]) if t in gold]
        prefix += passages(paragraphs, d["question"]) + f" {d['answer']}\n\n"
    examples = []
    for d in hub("hotpotqa/hotpot_qa", "distractor", split="validation"):
        gold = set(d["supporting_facts"]["title"])
        paragraphs = [(t, "".join(s)) for t, s in zip(d["context"]["title"], d["context"]["sentences"])]
        prompt = prefix + passages(paragraphs, d["question"])
        while len(tok(prompt)["input_ids"]) > HOTPOT_MAX_PROMPT and any(t not in gold for t, _ in paragraphs):  # drop the last distractor
            last = max(k for k, (t, _) in enumerate(paragraphs) if t not in gold)
            paragraphs = paragraphs[:last] + paragraphs[last + 1:]
            prompt = prefix + passages(paragraphs, d["question"])
        examples.append(Example(prompt, d["answer"], 24, STOP + ("\n",), "hotpotqa"))
    return examples


def score_hotpotqa(text: str, example: Example) -> float:
    return hotpot_f1(text.strip(), example.reference)


# LongBench-E, English tasks. A prompt above the limit keeps its first and last half and loses the tokens between them.
# This is the official protocol for models with a 4K window.

def rouge_l(prediction: str, reference: str) -> float:
    from rouge import Rouge
    try:
        return Rouge().get_scores([prediction], [reference], avg=True)["rouge-l"]["f"]
    except Exception:  # an empty prediction
        return 0.0


def qa_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def retrieval(prediction: str, reference: str) -> float:
    paragraph = re.findall(r"Paragraph (\d+)", reference)
    numbers = re.findall(r"\d+", prediction)
    return sum(n == paragraph[0] for n in numbers) / len(numbers) if paragraph and numbers else 0.0


def count(prediction: str, reference: str) -> float:
    numbers = re.findall(r"\d+", prediction)
    return sum(n == str(reference) for n in numbers) / len(numbers) if numbers else 0.0


LONGBENCH_METRIC = {"hotpotqa_e": qa_f1, "2wikimqa_e": qa_f1, "multifieldqa_en_e": qa_f1, "qasper_e": qa_f1, "gov_report_e": rouge_l,
                    "samsum_e": rouge_l, "passage_retrieval_en_e": retrieval, "passage_count_e": count}


def load_longbench(tok, options: Options) -> list[Example]:
    examples = []
    for task in LONGBENCH_TASKS:
        for d in hub("Xnhyacinth/LongBench", task, split="test"):
            prompt = d["context"] + d["question"] + d["answer_prefix"]
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) > LONGBENCH_MAX_PROMPT:
                half = LONGBENCH_MAX_PROMPT // 2
                prompt = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
            examples.append(Example(prompt, list(d["answers"]), int(d["max_new_tokens"]), (), task))
    return examples


def score_longbench(text: str, example: Example) -> float:
    if example.group == "gov_report_e":
        prediction = text.strip()
    else:  # the first non-empty line, as for a base model in the official protocol
        lines = [line for line in text.lstrip("\n").split("\n") if line.strip()]
        prediction = lines[0].strip() if lines else ""
    return max(LONGBENCH_METRIC[example.group](prediction, answer) for answer in example.reference)


# RULER, generated by ruler.sh: 13 tasks of 500 examples

def ruler_family(task: str) -> str:
    return task.split("_")[0] if task.startswith(("niah", "qa")) else task


def load_ruler(tok, options: Options) -> list[Example]:
    if options.data_dir is None or not Path(options.data_dir).is_dir():
        raise SystemExit("RULER needs --data-dir with the folder that benchmarks/ruler.sh made")
    examples = []
    for task in RULER_TASKS:
        for line in open(Path(options.data_dir) / task / "validation.jsonl"):
            d = json.loads(line)
            examples.append(Example(d["input"] + d.get("answer_prefix", ""), d["outputs"], RULER_NEW_TOKENS[ruler_family(task)], (), task))
    return examples


def score_ruler(text: str, example: Example) -> float:
    prediction = re.sub(r"[\x00-\x1f]", "\n", text.strip()).strip().lower()
    hits = [float(answer.lower() in prediction) for answer in example.reference]
    return max(hits) if ruler_family(example.group) == "qa" else sum(hits) / len(hits)


# Passkey retrieval: a five-digit key hidden at a random depth among grade-school problems

def passkey_examples(tok, n: int, length: int, seed: int = PASSKEY_SEED) -> list[Example]:
    """Each prompt holds as many filler sentences as fit below `length` tokens. A binary search finds that number of sentences."""
    rng = random.Random(seed)
    filler = [d["question"] for d in hub("openai/gsm8k", "main", split="train").select(range(PASSKEY_FILLER))]
    tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    examples = []
    for _ in range(n):
        key = str(rng.randint(10000, 99999))
        start = rng.randint(0, 2000)
        text = lambda m: " ".join(filler[(start + j) % len(filler)] for j in range(m))
        high = max(8, length // 40)
        while tokens(text(high)) < length - 80:
            high *= 2
        low = 0
        while low < high:
            mid = (low + high) // 2
            low, high = (low, mid) if tokens(text(mid)) >= length - 80 else (mid + 1, high)
        sentences = [filler[(start + j) % len(filler)] for j in range(low)]
        sentences.insert(rng.randint(1, len(sentences) - 1), f"The pass key is {key}. Remember it. {key} is the pass key.")
        prompt = "There is a pass key hidden in the text below. Find it.\n\n" + " ".join(sentences)
        prompt += "\n\nWhat is the pass key? The pass key is"
        examples.append(Example(prompt, key, PASSKEY_NEW_TOKENS, (), "passkey"))
    return examples


def load_passkey(tok, options: Options) -> list[Example]:
    return passkey_examples(tok, PASSKEY_EXAMPLES, options.length)


def score_passkey(text: str, example: Example) -> float:
    return float(example.reference in text.strip())


TASKS = {
    "gsm8k": Task(load_gsm8k, score_gsm8k, binary=True),
    "hotpotqa": Task(load_hotpotqa, score_hotpotqa, binary=False),
    "longbench": Task(load_longbench, score_longbench, binary=False),
    "ruler": Task(load_ruler, score_ruler, binary=False),
    "passkey": Task(load_passkey, score_passkey, binary=True),
}
