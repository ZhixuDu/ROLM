# Projects that this code builds on

This repository contains no copy of the projects below. It calls them, follows their file formats, or reimplements a published rule.

| project | license | how it is used |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | `rolm/vllm` is a plug-in. It uses vLLM's layers, its paged cache, and its FlashAttention kernels. |
| [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | Apache-2.0 | `rolm/vllm/looped.py` follows the layer layout of the released model code. |
| [Recurrent-OLMo-2 and Recurrent-Llama-3.2](https://huggingface.co/smcleish) | Apache-2.0 | Same file, same purpose. |
| [Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | OpenMDW-1.1 | `rolm/vllm/dory2.py` patches the model class of the authors' vLLM branch at run time. |
| [RULER](https://github.com/NVIDIA/RULER) | Apache-2.0 | `benchmarks/ruler.sh` clones it to generate the test sets. The scoring follows its rules. |
| [LongBench](https://github.com/THUDM/LongBench) | MIT | `benchmarks/tasks.py` follows its metrics. |
| [HotpotQA](https://github.com/hotpotqa/hotpot) | Apache-2.0 (code) | `benchmarks/tasks.py` follows its answer normalization and F1 score. |
| [WISE](https://arxiv.org/abs/2609.27373), [FlashLoop](https://arxiv.org/abs/2609.29812), [StreamingLLM](https://arxiv.org/abs/2309.17453) | | `rolm/baselines/` reimplements the published rules from the papers. |

The models and the data sets have their own licenses. Check them before you use the models or redistribute the data.
