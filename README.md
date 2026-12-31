<div align="center">

# ROLM

### Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models

[Zhixu Du](https://zhixudu.github.io), Yuhan Cheng, Hancheng Ye, Dongting Li, Mingyuan Ma, Hai (Helen) Li, Yiran Chen

[![arXiv](https://img.shields.io/badge/arXiv-2612.46794-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.46794)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb?style=flat-square)](https://zhixudu.github.io/projects/rolm/)
[![vLLM](https://img.shields.io/badge/vLLM-0.14.1-30a14e?style=flat-square)](https://github.com/vllm-project/vllm)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow?style=flat-square)](LICENSE)

</div>

**Looped language models read the whole key-value cache again in every loop. ROLM reads it in 3 of 32 loops and makes decode steps 3.3× faster in vLLM, with no training and accuracy within one point of exact attention.**

ROLM treats chunks of the context as the experts of a mixture-of-experts layer. A read runs all experts and stores the output of every chunk. The loops that follow run only the router, one dot product per chunk, and read again the one chunk that the router trusts most.

<p align="center">
  <img src="assets/method.png" width="900" alt="Three panels with four loops of one token each. (a) Exact attention reads all distant chunks and the near tokens at every loop; the weight of the chunk with the needle grows from 0.01 at loop 1 to 1.00 at loop 4. (b) Frozen reuse reads once and keeps the weight at 0.01. (c) ROLM reads once, updates the weights at every loop, and reads only the top chunk again; its weights follow exact attention.">
</p>

## News

- **[2026/12]** Code released. Paper on [arXiv](https://arxiv.org/abs/2612.46794).

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Highlights

- **Attention over chunks is a mixture of experts.** Cut the distant context into 128 chunks. Each chunk is an expert that contributes its output, and a softmax over one log-mass per chunk is the router. Reading the cache runs the experts, which is expensive. The router is cheap.
- **A first-order router.** A read also stores the gradient of each log-mass with respect to the query, at no extra read. In later loops, one dot product per chunk moves each log-mass to the current query. The chunk with the largest log-mass is read again, together with the 64 near tokens (4 sinks and the 60 most recent tokens).
- **Three reads are enough.** The query of a token settles after the first loops. With 32 loops, ROLM reads the distant context at loops 1, 8 and 16 (the first loop, after a quarter, after half). Dory2.0, with 4 loops, reads once.
- **No training, no calibration, a proven bound.** The error of each attention output is bounded (Proposition 1 of the paper). `tests/test_reference.py` checks the bound on 3,000 random cases.
- **Drop-in for vLLM.** A plug-in with two fused Triton kernels that read vLLM's paged cache, run inside CUDA graphs, and handle batches that mix prompts and decoding. Pass `hf_overrides={"rolm": {}}`; nothing else changes.

## Results

All numbers are from the paper. Speed: vLLM 0.14.1 on one idle A100-80GB, 16-bit weights, compiled CUDA graphs. The decode step is the median time between two tokens of a request.

**Most of a decode step is spent re-reading the cache.** With 32 loops at a 4K context, the attention of Huginn moves 10.8 GB per generated token. With 64 requests at 3.7K context, these reads take 488 of the 595 ms of a step (82%). ROLM keeps all 32 loops and moves 15% of the bytes.

<p align="center">
  <img src="assets/cost.png" width="520" alt="Left: gigabytes that attention moves per token on Huginn at 4K context: 0.3 with 1 loop, 10.8 with 32 loops, 1.6 with ROLM. Right: decode step of 595 ms with exact attention, mostly K/V reads, against 180 ms with ROLM.">
</p>

**Decode steps are 3.3× faster on Huginn, and the gain grows with the context.**

| model | requests | context | exact (ms) | ROLM (ms) | speedup |
|---|---:|---:|---:|---:|---:|
| Huginn-0125, 32 loops | 32 | 3.7K | 319 | 127 | 2.51× |
| | 64 | 1.0K | 230 | 141 | 1.63× |
| | 64 | 2.0K | 363 | 155 | 2.34× |
| | 64 | 3.7K | 595 | **180** | **3.30×** |
| | 128 | 1.0K | 409 | 203 | 2.02× |
| | 128 | 2.0K | 682 | 231 | 2.95× |
| Recurrent-Llama-3.2, 32 loops | 64 | 3.7K | 94.8 | 49.4 | 1.92× |
| | 64 | 8K | 167 | 61.5 | 2.71× |
| | 64 | 16K | 301 | 84.3 | 3.58× |
| | 64 | 32K | 570 | **129** | **4.42×** |
| Dory2.0-4B, 4 loops | 16 | 16K | 25.7 | 23.4 | 1.10× |
| | 16 | 64K | 53.1 | 35.6 | 1.49× |
| | 16 | 128K | 90.1 | **52.7** | **1.71×** |

<p align="center">
  <img src="assets/speed.png" width="900" alt="Bar charts of decode step time with exact attention and ROLM for Huginn (1.6× to 3.3×), Llama-3.2 (1.9× to 4.4×) and Dory2.0-4B (1.1× to 1.7×).">
</p>

With prompt processing included and 256 new tokens per request, Huginn's throughput rises from 61.2 to 98.8 tokens per second (1.6×). Each additional loop adds 18.0 ms to a step of Huginn with exact attention and 3.7 ms with ROLM, so the speedup grows with the number of loops: 2.0× with 10, 2.5× with 16, 3.3× with 32, and 3.9× with 64.

**Accuracy stays within one point of exact attention on four model families.** Frozen reuse keeps the outputs and the weights of the last read; it reads at the same loops as ROLM. ↓ marks a significant drop from exact attention (paired tests, p < 0.05). Traffic: bytes that attention moves with ROLM, in % of exact attention, at 4K context (128K for Dory2.0).

| Huginn-0125, 32 loops | GSM8K | HotpotQA | LongBench | RULER | passkey |
|---|---:|---:|---:|---:|---:|
| exact attention | 20.1 | 44.5 | 22.1 | 61.7 | 70.4 |
| frozen reuse | 11.9↓ | 44.1↓ | 20.3↓ | 49.3↓ | 69.8 |
| **ROLM** (reads at 1, 8, 16; traffic 15%) | **19.8** | **44.4** | **21.9** | **61.5** | **70.4** |

| Recurrent-Llama-3.2, 32 loops | GSM8K | LongBench | RULER | passkey |
|---|---:|---:|---:|---:|
| exact attention | 47.8 | 14.8 | 37.6 | 97.8 |
| frozen reuse | 46.5 | 14.8 | 34.9↓ | 97.4 |
| **ROLM** (reads at 1, 8, 16; traffic 28%) | **48.7** | **14.8** | **37.7** | **97.8** |

| Recurrent-OLMo-2, GSM8K | 4 loops | 8 loops | 16 loops | 32 loops |
|---|---:|---:|---:|---:|
| exact attention | 39.0 | 43.3 | 44.0 | 47.7 |
| frozen reuse | 39.5 | 43.0 | 43.8 | 46.4 |
| **ROLM** | **39.9** | **43.1** | **44.0** | **48.1** |
| reads at loops | 1, 2 | 1, 2, 4 | 1, 4, 8 | 1, 8, 16 |
| traffic (%) | 54 | 43 | 24 | 15 |

| Dory2.0-4B, 4 loops | GSM8K | LongBench v2 (up to 128K) |
|---|---:|---:|
| exact attention | 90.3 | 37.2 |
| frozen reuse | 87.9↓ | 38.8 |
| **ROLM** (reads at 1; traffic 27%) | **89.9** | **37.4** |

None of the changes of ROLM is significant. On the 13 RULER tasks with Huginn, frozen reuse falls more than 5 points below exact attention on 10 tasks, and the largest loss of ROLM on any task is 0.8 points.

**Half the step time of WISE and FlashLoop at comparable accuracy.** Huginn, 64 requests at 3.7K context, same 16-bit cache for every method. WISE and FlashLoop use their published settings for Huginn. Needle and multi average the three single-needle and the three multi-key tasks of RULER.

| method | traffic (%) | step (ms) | LongBench | needle | multi | RULER |
|---|---:|---:|---:|---:|---:|---:|
| exact attention | 100 | 595 | 22.1 | 98.4 | 51.9 | 61.7 |
| StreamingLLM | 18 | 195 | 16.4↓ | 5.3 | 3.8 | 9.3↓ |
| WISE | 52 | 362 | 22.3 | 98.3 | 52.9 | 62.2 |
| FlashLoop | 50 | 363 | 22.1 | 98.3 | 51.8 | 61.4↓ |
| FlashLoop, 20% of the keys | 30 | 253 | 22.1 | 98.3 | 51.2 | 61.0↓ |
| exact attention, 10 loops | 31 | 199 | 21.8↓ | 98.1 | 47.7 | 61.1↓ |
| frozen reuse | 11 | 156 | 20.3↓ | 89.6 | 37.8 | 49.3↓ |
| **ROLM** | **15** | **180** | **21.9** | **98.3** | **52.1** | **61.5** |

**Three reads are enough, because the query settles.** The error that a read leaves stays flat in all later loops and depends on the loop of the read: 15% after a read at loop 2, 5.9% at loop 4, 1.6% at loop 8, and 0.2% at loop 16 (128 chunks). More chunks leave less error at every read.

<p align="center">
  <img src="assets/settle.png" width="900" alt="(a) Passkey accuracy is 71.0, 71.0 and 70.8 when nothing, the output, or the weight is kept from an earlier read, and 37.0 when both are kept. (b) The output error after a read at loop 2, 4, 8 or 16 stays flat over the later loops. (c) The error falls with the loop of the read, lowest for 128 chunks.">
</p>

**The router is what matters.** KL divergence of the next-token distribution from exact attention on Huginn development prompts (×10⁻³, lower is better):

| setting | traffic (%) | KL |
|---|---:|---:|
| ROLM | 15 | 0.37 |
| router, but no top chunk | 14 | 0.72 |
| top chunk, but no router | 15 | 50 |
| neither (frozen reuse) | 11 | 46 |
| reads at loops 1, 8 (two reads) | 12 | 2.69 |
| reads at loops 1, 6, 12, 18 (four reads) | 18 | 0.16 |
| exact attention, 10 loops | 31 | 4.39 |

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/ZhixuDu/ROLM.git
   cd ROLM
   ```

2. Install ROLM with vLLM 0.14.1 (Linux, an NVIDIA GPU, Python 3.10 to 3.13). This environment serves Huginn-0125, Recurrent-OLMo-2 and Recurrent-Llama-3.2.

   ```bash
   pip install -e ".[vllm]"
   ```

3. *(Optional)* Install the benchmark and test dependencies.

   ```bash
   pip install -e ".[vllm,benchmarks,test]"
   ```

4. *(Optional, Dory2.0 only)* Dory2.0 needs a separate environment with Python 3.11 or newer and the [vLLM branch of its authors](https://github.com/vllm-project/vllm/pull/69214). The other models do not run in that environment.

   ```bash
   VLLM_USE_PRECOMPILED=1 \
   VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227 \
   pip install "git+https://github.com/fladhak/vllm.git@ff70447f1857821d232112f52091037130156fb5"
   pip install -e .
   ```

   The two variables reuse vLLM's prebuilt kernels, as the Dory2.0 model card recommends. Without them, pip compiles vLLM and needs a CUDA toolkit.

## Quick start

vLLM finds the plug-in by itself, so you do not import `rolm`. One model option turns ROLM on:

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":  # vLLM may start its engine in a new process that imports this file again
    llm = LLM(
        model="tomg-group-umd/huginn-0125",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        hf_overrides={"rolm": {}},
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    print(llm.generate(["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=16))[0].outputs[0].text)
```

It prints `Paris. It is the largest city in France and the second largest in Europe.` The same options work for the server:

```bash
vllm serve tomg-group-umd/huginn-0125 --trust-remote-code --dtype bfloat16 --max-model-len 4096 \
    --hf-overrides '{"rolm": {}}' \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

Without `"rolm"`, the same models run with exact attention. To compare the two on your GPU, run `python examples/generate.py --attention exact` and then `python examples/generate.py --attention rolm`.

**Models.**

| model | Hugging Face name | `hf_overrides` |
|---|---|---|
| Huginn-0125 | `tomg-group-umd/huginn-0125` | `{"rolm": {}}` |
| Recurrent-OLMo-2 | `smcleish/Recurrent-OLMo-2-0425-train-recurrence-32` (also `-4`, `-8`, `-16`) | `{"rolm": {}}` |
| Recurrent-Llama-3.2 | `smcleish/Recurrent-Llama-3.2-train-recurrence-32` | `{"rolm": {}}` |
| Dory2.0-4B | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | `{"rolm": {}, "recurrent_kv_cache_mode": "last_loop", "n_recurrent_loops": 4}` |

For the first three, `{"mean_recurrence": 10}` changes the number of loops.

**Settings.** The defaults are the settings of the paper, the same for every model and benchmark. They were chosen once, on separate development prompts.

| setting | default | meaning |
|---|---|---|
| `chunks` | 128 | The distant context is cut into this many chunks. A power of two. |
| `reads` | first loop, a quarter, half | Loops that read everything. For 32 loops: 1, 8, 16. Dory2.0 reads once, at loop 1. |
| `sinks` | 4 | Tokens at the start of the context that every loop reads. At most 16. |
| `window` | 60 | Most recent tokens before the current one that every loop reads. With the sinks, these are the 64 near tokens. |
| `top` | 1 | Chunks that every routing loop reads again. |
| `frozen` | `false` | Control experiment: the chunk weights stay as they were at the read. |

For example, `{"rolm": {"chunks": 256, "top": 2}}` stays closer to exact attention and moves more data.

**Scope.**

- The gain grows with the context, the number of requests, and the number of loops. Prompts of a few hundred tokens save little or nothing.
- ROLM speeds up decoding. Prompt processing keeps vLLM's attention.
- All loops of a model must share one key-value cache, written by the last loop. On Huginn, Recurrent-OLMo-2 and Recurrent-Llama-3.2 this layout is within noise of a separate cache per loop and needs 1/R of the memory. Ouro loses accuracy with a shared cache, so ROLM does not support it.
- ROLM runs on one GPU per model, with an unquantized cache, vLLM's FlashAttention backend, and no speculative decoding. With other engine arguments, the engine stops at start with an error that names what to change.
- vLLM does not plan memory for the outputs that ROLM stores (about 11 MB per request on Huginn). If the engine runs out of memory at start, lower `gpu_memory_utilization` or `max_num_seqs`.

## Reproducing the paper

The scripts in `benchmarks/` produce the accuracy and the speed results, with the prompts, scoring and paired tests of the paper. For example, Huginn on RULER with exact attention and with ROLM:

```bash
pip install -e ".[vllm,benchmarks]"
MODEL=tomg-group-umd/huginn-0125
benchmarks/ruler.sh $MODEL data/ruler_huginn
python benchmarks/accuracy.py --model $MODEL --task ruler --attention exact --data-dir data/ruler_huginn --out results/huginn_ruler_exact.json
python benchmarks/accuracy.py --model $MODEL --task ruler --attention rolm  --data-dir data/ruler_huginn --out results/huginn_ruler_rolm.json
python benchmarks/accuracy.py --compare results/huginn_ruler_exact.json results/huginn_ruler_rolm.json
python benchmarks/speed.py --model $MODEL --attention rolm -C 64 -P 3700
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) maps every table and figure of the paper to the command that produces it. [benchmarks/README.md](benchmarks/README.md) describes the tasks and how they are scored.

Run the tests with `pytest -m "not gpu and not engine"` (CPU), `pytest -m "gpu and not engine"` (kernels against the reference), and `pytest -m engine` (starts vLLM, downloads models, needs up to 12 GB of GPU memory).

## Repository layout

```
rolm/
  config.py        settings, and what each loop does
  reference.py     the algorithm in plain PyTorch (Algorithm 1 of the paper)
  kernels.py       the read and router kernels, in Triton
  reuse.py         the state between loops, and the interface to a serving engine
  types.py         the tensors that the kernels and the engine exchange
  vllm/            vLLM plug-in: Huginn, Recurrent-OLMo-2, Recurrent-Llama-3.2, and Dory2.0
  baselines/       WISE, FlashLoop and StreamingLLM behind the same interface
benchmarks/        accuracy, speed and kernel timing, with the prompts of the paper
examples/          a pass-key example that times exact attention against ROLM
tests/             reference, kernels, baselines, plug-in, benchmark scorers
docs/REPRODUCE.md  map from each paper table and figure to its command
assets/            figures of the paper
```

## Citation

If you find ROLM useful, please cite:

```bibtex
@article{du2026rolm,
  title   = {Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models},
  author  = {Du, Zhixu and Cheng, Yuhan and Ye, Hancheng and Li, Dongting and Ma, Mingyuan and Li, Hai (Helen) and Chen, Yiran},
  journal = {arXiv preprint arXiv:2612.46794},
  year    = {2026}
}
```

## License

Code is released under the [Apache-2.0 License](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) lists the projects that this code builds on. Model checkpoints and datasets are distributed by their owners under their own licenses.

## Acknowledgements

ROLM builds on [vLLM](https://github.com/vllm-project/vllm) and [Triton](https://github.com/triton-lang/triton), and on the looped checkpoints released by the authors of [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125), [Recurrent-OLMo-2 and Recurrent-Llama-3.2](https://huggingface.co/smcleish), and [Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). The benchmarks use [RULER](https://github.com/NVIDIA/RULER), [LongBench](https://github.com/THUDM/LongBench), [HotpotQA](https://hotpotqa.github.io) and [GSM8K](https://github.com/openai/grade-school-math).
