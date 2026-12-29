# Benchmarks

Scripts for the accuracy and the decode times of the paper, with the prompts and the scoring that we used. [docs/REPRODUCE.md](../docs/REPRODUCE.md) maps each table and figure of the paper to a command.

| file | what it does |
|---|---|
| `tasks.py` | the five tasks: prompts, stop strings, token limits, scorers |
| `accuracy.py` | decodes a task with vLLM and writes every answer; `--compare` tests two runs against each other |
| `speed.py` | time between two tokens and tokens per second for C requests of P tokens |
| `ruler.sh` | generates the 13 RULER tasks with NVIDIA's code |
| `kernels.py` | GPU time of the read and of the router relative to a FlashAttention read of the same cache |
| `dory2_speed.py` | time of one decode step of Dory2.0 at 16K, 64K, and 128K context |

## Setup

```bash
pip install -e ".[vllm,benchmarks]"
```

The data sets come from the Hugging Face Hub (`openai/gsm8k`, `hotpotqa/hotpot_qa`, `Xnhyacinth/LongBench`) and are downloaded on first use. RULER is generated, see below.

## Tasks

| `--task` | examples | prompt | score |
|---|---|---|---|
| `gsm8k` | 1,319 test problems | five fixed examples from the training split, then `Question: ... Answer:`; at most 256 new tokens | the last number of the answer equals the reference |
| `hotpotqa` | 7,405 questions of the distractor validation set | two fixed examples (gold paragraphs only), then all paragraphs of the question; distractors are dropped from the end until the prompt fits 4,000 tokens; at most 24 new tokens, stop at a line break | F1 of the answer words (official normalization) |
| `longbench` | 2,174 examples, 8 English tasks of LongBench-E | the official instructions; a prompt above 3,500 tokens keeps its first and last 1,750 tokens; new tokens as in LongBench | the official metric of each task, first line of the answer except for `gov_report_e` |
| `ruler` | 13 tasks x 500 | made by `ruler.sh`, at most 128, 30, 120, 50 or 32 new tokens by task family | the official string match; share of needles found, best hit for the two QA tasks |
| `passkey` | 500 prompts | a five-digit key at a random depth in grade-school problems, `--length` tokens (3,800 by default), seed 7, 8 new tokens | the key is in the answer |

Decoding is greedy. Every example of the task is used unless you pass `--limit`.
GSM8K, passkey and the other right-or-wrong scores are in percent of examples; the others are percent of the maximal score.
A score is the mean of the group means, where a group is a LongBench or RULER task, so every task counts once.

## Paired tests

`accuracy.py --compare BASE OTHER` prints the score of each file, the change (OTHER minus BASE) and a paired test on the same examples.
The two right-or-wrong tasks give the number of examples that OTHER lost and gained and the exact McNemar p-value.
The graded tasks give a 95% bootstrap interval (2,000 draws, examples resampled within each task) and the Wilcoxon signed-rank p-value.
With several groups it also lists the score of every group.

## Speed

`speed.py` starts C requests together, each with a passkey prompt of about P tokens, asks for 256 new tokens and ignores the end-of-text token. It prints

* the median time between two consecutive tokens of one request, over all requests (milliseconds). This is the decode step of the paper.
* tokens per second of the whole run, counting prompt processing and all generated tokens.

`--out` also writes both to a JSON file.

`dory2_speed.py` times Dory2.0 with 16 requests of random tokens. The step is the time for 1 + N new tokens minus the time for 1 new token, divided by N, both on a warm prefix cache.

## RULER

`ruler.sh MODEL OUT_DIR` clones NVIDIA's RULER at commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`, fetches its word list and text sources, and runs its generator
for the 13 tasks: 500 examples each, 4,096 tokens in all (prompt and answer), base-model template, the tokenizer of MODEL at the revision that we used, and the
generator's default seed of 42. The lengths depend on the tokenizer, so make one folder per model. The text sources are downloaded from the web;
the essays of Paul Graham are fetched from his site, and if they changed since our download, the RULER prompts differ in those words.
