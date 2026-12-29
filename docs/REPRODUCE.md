# Reproducing the paper

This page maps every table and figure of the paper to the command that produces it. The tasks, prompts and scoring are described in [benchmarks/README.md](../benchmarks/README.md).

## Setup

```bash
pip install -e ".[vllm,benchmarks]"
mkdir -p results
```

Dory2.0 runs in its own environment (see the main README, Installation step 4).

Generate RULER once per tokenizer:

```bash
benchmarks/ruler.sh tomg-group-umd/huginn-0125 data/ruler_huginn
benchmarks/ruler.sh smcleish/Recurrent-Llama-3.2-train-recurrence-32 data/ruler_llama
```

## Building blocks

**Accuracy.** One model, one task, one method per run:

```bash
python benchmarks/accuracy.py --model MODEL --task TASK --attention METHOD [--options JSON] [--data-dir DIR] --out results/RUN.json
python benchmarks/accuracy.py --compare results/EXACT.json results/OTHER.json
```

`TASK` is `gsm8k`, `hotpotqa`, `longbench`, `ruler` or `passkey`. `--data-dir` is needed for `ruler`. Every example of the task is used, with greedy decoding and 64 requests in flight. `--compare` prints both scores, the change, the score of every task of RULER or LongBench, and the paired test of the paper: lost / gained and the exact McNemar p for GSM8K and passkey, and a 95% bootstrap interval and the Wilcoxon signed-rank p for the graded tasks.

**Speed.** C requests of about P tokens, 256 new tokens each:

```bash
python benchmarks/speed.py --model MODEL --attention METHOD [--options JSON] -C 64 -P 3700 --out results/RUN.json
```

It prints the decode step (median time between two tokens of a request) and the tokens per second of the whole run.

**Methods and variants.**

| name in the paper | `--attention` | `--options` |
|---|---|---|
| exact attention | `exact` | |
| ROLM | `rolm` | |
| frozen reuse | `rolm` | `'{"rolm": {"chunks": 1, "top": 0, "frozen": true}}'` |
| ROLM, 1 chunk | `rolm` | `'{"rolm": {"chunks": 1, "top": 0}}'` |
| ROLM, no top chunk | `rolm` | `'{"rolm": {"top": 0}}'` |
| ROLM, 256 near tokens | `rolm` | `'{"rolm": {"window": 252}}'` |
| WISE | `wise` | |
| FlashLoop | `flashloop` | |
| FlashLoop, 20% | `flashloop` | `'{"flashloop": {"first": 0.2, "last": 0.2}}'` |
| StreamingLLM | `streaming` | |
| 10 loops, also for the prompt | any | `'{"mean_recurrence": 10}'` (merge with the method's options) |

Frozen reuse keeps the outputs and the weights of the read. With frozen weights the number of chunks does not change the result, so one chunk gives the same output with the cheapest kernels. The defaults of WISE and FlashLoop are their published settings for Huginn, and those of StreamingLLM are 4 full loops, then the first 4 and the last 256 tokens.

**Models.**

| short name | `--model` |
|---|---|
| Huginn | `tomg-group-umd/huginn-0125` |
| Llama-3.2 | `smcleish/Recurrent-Llama-3.2-train-recurrence-32` |
| OLMo-2, R loops | `smcleish/Recurrent-OLMo-2-0425-train-recurrence-R` with R in 4, 8, 16, 32 |
| Dory2.0-4B | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (only through `benchmarks/dory2_speed.py`) |

## Tables

| paper | what | command |
|---|---|---|
| Table 1, Huginn | GSM8K, HotpotQA, LongBench, RULER, passkey | `accuracy.py --model Huginn --task T` for each task, with `exact`, `rolm`, and frozen reuse; then `--compare` against exact |
| Table 1, Llama-3.2 | GSM8K, LongBench, RULER, passkey | the same with `--model Llama-3.2` and `--data-dir data/ruler_llama` |
| Table 1, OLMo-2 | GSM8K at 4, 8, 16, 32 loops | `--task gsm8k` with the four OLMo-2 checkpoints. The default reads are 1, 2 / 1, 2, 4 / 1, 4, 8 / 1, 8, 16 |
| Table 2 | RULER by task | the RULER runs of Table 1 plus ROLM, 1 chunk and ROLM, no top chunk; `--compare` prints every task |
| Table 3 | traffic, step and accuracy of all methods on Huginn | accuracy: `--task longbench` and `--task ruler` with every method of the table; step: `speed.py --model Huginn -C 64 -P 3700` with every method |
| Table 7 | GPU time of the two kernels | `python benchmarks/kernels.py --out results/kernels.json` (Huginn, Llama-3.2 and Dory2.0 shapes) |
| Table 8 | 32 against 10 loops | the runs of Table 1 and the same with `--options '{"mean_recurrence": 10}'` for `exact` and `rolm` (ROLM then reads at loops 1, 3, 5) |
| Table 9, Huginn | step times | `speed.py --model Huginn` with `-C 32 -P 3700`, `-C 64 -P 1000`, `-C 64 -P 2000`, `-C 64 -P 3700`, `-C 128 -P 1000`, `-C 128 -P 2000`; fewer loops: `--attention exact --options '{"mean_recurrence": 10}'` |
| Table 9, Llama-3.2 | step times | `speed.py --model Llama-3.2 -C 64` with `-P 3700`, `8000`, `16000`, `32000` (the context window follows from `-P`); fewer loops: `--options '{"mean_recurrence": 10}'` |
| Table 9, Dory2.0 | step times at 16K, 64K, 128K | `python benchmarks/dory2_speed.py --attention exact --out results/dory_exact.json`, then `--attention rolm`; fewer loops: `--attention exact --loops 2` |
| Table 10 | step and throughput of variants on Huginn | `speed.py --model Huginn -C 64 -P 3700` with each variant; 16 and 64 loops: `--options '{"mean_recurrence": 16}'` or `64` |
| Table 11 | RULER by task for the baselines and 10 loops | `--task ruler` with `wise`, `flashloop`, FlashLoop 20%, `streaming`, and `exact` / `rolm` with 10 loops |
| Table 12 | LongBench-E by task | the `longbench` runs of Tables 1 and 3; `--compare` prints every task |
| Table 14 | every accuracy run, paired with exact attention | `--compare` of each run of Tables 1 to 3 against its exact run |

Numbers quoted in the text:

| quote | command |
|---|---|
| passkey at 8K on Llama-3.2 (80.4%) | `accuracy.py --model Llama-3.2 --task passkey --length 8000 --max-model-len 8400` |
| ROLM with 10 loops on Llama-3.2 at 32K (87 ms) | `speed.py --model Llama-3.2 --attention rolm -C 64 -P 32000 --options '{"mean_recurrence": 10}'` |
| ROLM with two reads on Dory2.0 (24.7, 43.5, 66.0 ms) | `dory2_speed.py --attention rolm --rolm '{"reads": [1, 2]}' --out results/dory_two_reads.json` |
| answers of frozen reuse and ROLM on one RULER task (Figure 5) | the `text` fields of the group `niah_single_1` in the RULER result files |

## Figures

| paper | content | source |
|---|---|---|
| Figure 1, right | decode step of Huginn with 64 requests at 3.7K | Table 9; the K/V share is the time of one FlashAttention read (`benchmarks/kernels.py`) times the 128 reads of a step |
| Figure 1, left | bytes moved per token | computed from the model shapes and the read schedule (Appendix D of the paper) |
| Figure 4 | decode step times | Table 9 |

## What these scripts do not cover

- The accuracy of Dory2.0 (Table 1, GSM8K and LongBench v2). The plug-in runs Dory2.0 with ROLM, but `benchmarks/accuracy.py` has no LongBench v2 task and no Dory2.0 prompt format.
- Exact attention that decodes with 10 loops after a prompt processed with 32 loops (the "exact, 10 loops" rows of Tables 1 to 3, 12 and 14). `mean_recurrence` sets the loops for the prompt and for new tokens together, which is the "prompt too" setting of Tables 8, 10 and 11.
- The distance to exact attention in Tables 4 and 13 (KL divergence and hidden-state error), one cache per loop (Table 5), full first-order reuse (Table 6), periodic reads and top-x% re-reads (Table 15), and the measurements of Figures 2 and 3.
- The traffic columns, which follow from the settings and the prompt lengths (Appendix D of the paper).

## Things to know

**Batch effects on Huginn.** In the paper, all methods on Huginn decode from one shared pass over each prompt, so they start from the same cache. `accuracy.py` runs each method on its own, so prompts are processed in other batches and the last digits differ. Two runs of exact attention can move by up to about one point.

**Timings need an idle card.** Another process on the GPU changes the step time. Check `nvidia-smi` first, run each setting more than once, and compare methods in the same session. The numbers of the paper come from an idle A100-80GB, and repeated runs agree within 1%.
